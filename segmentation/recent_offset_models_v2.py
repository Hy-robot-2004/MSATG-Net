# -*- coding: utf-8 -*-
"""
Recent point-cloud backbones adapted to the project's point-wise centre-offset task.

IMPORTANT:
- LitePTDenseOffset is a dense PyTorch adaptation inspired by LitePT-S.
  It preserves the high-level design (early local geometric aggregation,
  late PointROPE attention, hierarchical pooling and skip unpooling), but
  replaces the official sparse 3-D convolution / Pointcept serialization
  pipeline with dense KNN aggregation and Morton-ordered pooling. It must NOT
  be reported as an exact reproduction of the official LitePT-S implementation.
- PointeNetMGEOffset implements a dense task adaptation inspired by the core
  MGE/MLGA ideas from PointeNet (spatial-neighbour encoding, covariance-derived
  pseudo-normal/curvature and channel-wise adaptive branch aggregation). The
  optional driving-specific DSE head is intentionally omitted.
- Both models accept x: [B, C, N] (XYZ first; optional normals/features after)
  and return offsets: [B, 3, N], compatible with CenterOffsetLoss.
- Pure PyTorch only; no pointnet2_ops, spconv, torch_scatter or flash-attn.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_arg(args, name, default):
    return getattr(args, name, default) if args is not None else default


def _gather_points(points, idx):
    """
    points: [B, N, C]
    idx:    [B, M] or [B, M, K]
    return: [B, M, C] or [B, M, K, C]
    """
    b = points.shape[0]
    batch = torch.arange(b, device=points.device).view(
        b, *([1] * (idx.ndim - 1))
    ).expand_as(idx)
    return points[batch, idx]


# ---------------------------------------------------------------------------
# LitePT-S-inspired dense adaptation
# ---------------------------------------------------------------------------

def _spread_bits_10(v):
    """Interleave 10 bits of integer coordinates (Morton/Z-order helper)."""
    v = v.long() & 0x3ff
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def _morton_sort(xyz, feat):
    """
    Sort each cloud by a 3-D Morton code.
    xyz: [B,N,3], feat: [B,N,C]
    Returns sorted xyz/feat and inverse permutation (original index -> sorted index).
    """
    with torch.no_grad():
        xyz_min = xyz.amin(dim=1, keepdim=True)
        xyz_max = xyz.amax(dim=1, keepdim=True)
        q = ((xyz - xyz_min) / (xyz_max - xyz_min).clamp_min(1e-6) * 1023.0)
        q = q.long().clamp(0, 1023)
        code = (
            _spread_bits_10(q[..., 0])
            | (_spread_bits_10(q[..., 1]) << 1)
            | (_spread_bits_10(q[..., 2]) << 2)
        )
        order = torch.argsort(code, dim=1)
        inverse = torch.argsort(order, dim=1)
    xyz_sorted = _gather_points(xyz, order)
    feat_sorted = _gather_points(feat, order)
    return xyz_sorted, feat_sorted, inverse


def _pair_pool(xyz, feat):
    """
    Dense deterministic pooling over consecutive points in Morton order.
    N must be even. Coordinates are averaged; features are max pooled.
    """
    b, n, _ = xyz.shape
    if n % 2 != 0:
        raise ValueError("LitePTDenseOffset requires num_points divisible by 16.")
    xyz_out = xyz.reshape(b, n // 2, 2, 3).mean(dim=2)
    c = feat.shape[-1]
    feat_out = feat.reshape(b, n // 2, 2, c).amax(dim=2)
    return xyz_out, feat_out


def _apply_point_rope(q, xyz, base=100.0):
    """
    3-D Cartesian PointROPE applied to Q/K.
    q: [B,H,N,D], xyz: [B,N,3]. D must be divisible by 6.
    The head dimension is split equally across x/y/z axes.
    """
    b, h, n, d = q.shape
    if d % 6 != 0:
        return q
    axis_dim = d // 3
    half = axis_dim // 2
    out = []
    inv_freq = 1.0 / (
        base ** (torch.arange(half, device=q.device, dtype=q.dtype) / max(half, 1))
    )
    for axis in range(3):
        start = axis * axis_dim
        part = q[..., start:start + axis_dim].reshape(b, h, n, half, 2)
        angle = xyz[..., axis].to(q.dtype).unsqueeze(1).unsqueeze(-1) * inv_freq.view(1, 1, 1, half)
        cos = torch.cos(angle)
        sin = torch.sin(angle)
        a = part[..., 0]
        bb = part[..., 1]
        rotated = torch.stack((a * cos - bb * sin, a * sin + bb * cos), dim=-1)
        out.append(rotated.flatten(-2))
    return torch.cat(out, dim=-1)


class _LitePTConvBlock(nn.Module):
    """
    Dense local-geometry block inspired by the early local feature stages of LitePT.

    Unlike the previous 1-D convolution over Morton order, this block explicitly
    aggregates KNN neighbours in XYZ space. Morton ordering is still retained
    for the lightweight hierarchical pooling and inverse-order restoration.
    This remains a dense task adaptation, not the official sparse LitePT-S block.
    """
    def __init__(self, channels, k_neighbors=16):
        super().__init__()
        self.k_neighbors = int(k_neighbors)
        self.norm1 = nn.LayerNorm(channels)
        self.edge_mlp = nn.Sequential(
            nn.Linear(channels * 2 + 3, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Linear(channels, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(channels, channels, bias=False)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )
        self.drop = nn.Dropout(0.05)

    def forward(self, x, xyz, knn_idx=None):
        # x: [B,N,C], xyz: [B,N,3]
        if knn_idx is None:
            knn_idx, _ = _chunked_knn(xyz, xyz, self.k_neighbors)

        z = self.norm1(x)
        neighbour_feat = _gather_points(z, knn_idx)
        neighbour_xyz = _gather_points(xyz, knn_idx)

        rel_xyz = neighbour_xyz - xyz.unsqueeze(2)
        # Per-point scale normalization makes the positional encoding less
        # sensitive to the absolute scale of a scene.
        rel_scale = torch.linalg.vector_norm(rel_xyz, dim=-1).amax(
            dim=2, keepdim=True
        ).clamp_min(1e-6)
        rel_xyz = rel_xyz / rel_scale.unsqueeze(-1)

        center_feat = z.unsqueeze(2).expand_as(neighbour_feat)
        edge_input = torch.cat(
            [center_feat, neighbour_feat - center_feat, rel_xyz], dim=-1
        )
        edge_feat = self.edge_mlp(edge_input)
        local_feat = edge_feat.amax(dim=2)

        x = x + self.drop(self.out_proj(local_feat))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class _LitePTAttentionBlock(nn.Module):
    def __init__(self, channels, heads, mlp_ratio=4.0, rope_base=100.0, dropout=0.0):
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        self.rope_base = rope_base

        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, channels * 3, bias=True)
        self.proj = nn.Linear(channels, channels)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )

    def forward(self, feat, xyz):
        # feat: [B,N,C], xyz: [B,N,3]
        b, n, c = feat.shape
        z = self.norm1(feat)
        qkv = self.qkv(z).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Normalize coordinates per cloud to a stable range before PointROPE.
        with torch.no_grad():
            xyz_min = xyz.amin(dim=1, keepdim=True)
            xyz_max = xyz.amax(dim=1, keepdim=True)
            pos = 2.0 * (xyz - xyz_min) / (xyz_max - xyz_min).clamp_min(1e-6) - 1.0
        q = _apply_point_rope(q, pos, self.rope_base)
        k = _apply_point_rope(k, pos, self.rope_base)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        y = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        feat = feat + self.proj_drop(self.proj(y))
        feat = feat + self.mlp(self.norm2(feat))
        return feat


class LitePTDenseOffset(nn.Module):
    """
    LitePT-S-inspired dense point-cloud backbone adapted for centre-offset regression.

    Input : [B, input_dim, N], XYZ must be the first 3 channels.
    Output: [B, 3, N].

    The official LitePT uses sparse 3-D convolution, Pointcept serialization,
    GridPooling and PointROPE attention. This self-contained adaptation keeps
    the five-stage design and PointROPE attention principle, but replaces the
    sparse/grid operators with dense KNN local aggregation and Morton pooling.
    Do not describe this as an exact official LitePT-S reproduction.
    """
    def __init__(self, args=None, output_dim=3, input_dim=None, dropout=0.0):
        super().__init__()
        self.input_dim = int(input_dim or _get_arg(args, "input_dim", 6))
        if output_dim != 3:
            raise ValueError("This offset-regression adapter expects output_dim=3.")

        channels = [36, 72, 144, 252, 504]
        depths = [2, 2, 2, 6, 2]
        heads = [2, 4, 8, 14, 28]

        self.stem = nn.Sequential(
            nn.Conv1d(self.input_dim, channels[0], kernel_size=1, bias=False),
            nn.BatchNorm1d(channels[0]),
            nn.GELU(),
        )

        self.enc0 = nn.ModuleList([_LitePTConvBlock(channels[0], k_neighbors=16) for _ in range(depths[0])])
        self.down1 = nn.Sequential(nn.Linear(channels[0], channels[1]), nn.LayerNorm(channels[1]), nn.GELU())
        self.enc1 = nn.ModuleList([_LitePTConvBlock(channels[1], k_neighbors=16) for _ in range(depths[1])])
        self.down2 = nn.Sequential(nn.Linear(channels[1], channels[2]), nn.LayerNorm(channels[2]), nn.GELU())
        self.enc2 = nn.ModuleList([_LitePTConvBlock(channels[2], k_neighbors=16) for _ in range(depths[2])])
        self.down3 = nn.Sequential(nn.Linear(channels[2], channels[3]), nn.LayerNorm(channels[3]), nn.GELU())
        self.enc3 = nn.ModuleList([
            _LitePTAttentionBlock(channels[3], heads[3], dropout=dropout) for _ in range(depths[3])
        ])
        self.down4 = nn.Sequential(nn.Linear(channels[3], channels[4]), nn.LayerNorm(channels[4]), nn.GELU())
        self.enc4 = nn.ModuleList([
            _LitePTAttentionBlock(channels[4], heads[4], dropout=dropout) for _ in range(depths[4])
        ])

        # LitePT-S-style light decoder: unpool + projected skip addition.
        self.up3 = nn.Linear(channels[4], channels[3])
        self.up2 = nn.Linear(channels[3], channels[2])
        self.up1 = nn.Linear(channels[2], channels[1])
        self.up0 = nn.Linear(channels[1], channels[0])
        self.up_norm3 = nn.LayerNorm(channels[3])
        self.up_norm2 = nn.LayerNorm(channels[2])
        self.up_norm1 = nn.LayerNorm(channels[1])
        self.up_norm0 = nn.LayerNorm(channels[0])

        self.head = nn.Sequential(
            nn.Linear(channels[0], 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_dim),
        )

    @staticmethod
    def _run_conv_blocks(blocks, feat, xyz):
        # Compute geometric neighbours once per resolution and reuse them in
        # the residual blocks at that resolution.
        if not blocks:
            return feat
        knn_idx, _ = _chunked_knn(xyz, xyz, blocks[0].k_neighbors)
        for block in blocks:
            feat = block(feat, xyz, knn_idx)
        return feat

    @staticmethod
    def _run_attn_blocks(blocks, feat, xyz):
        for block in blocks:
            feat = block(feat, xyz)
        return feat

    @staticmethod
    def _unpool(feat, skip, proj, norm):
        feat = proj(feat).repeat_interleave(2, dim=1)
        if feat.shape[1] != skip.shape[1]:
            feat = feat[:, :skip.shape[1], :]
        return F.gelu(norm(feat + skip))

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("Expected input [B,C,N].")
        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} input channels, got {x.shape[1]}.")
        b, _, n = x.shape
        if n % 16 != 0:
            raise ValueError("LitePTDenseOffset requires num_points divisible by 16 (4096 is supported).")

        xyz = x[:, :3, :].transpose(1, 2).contiguous()
        feat0 = self.stem(x).transpose(1, 2).contiguous()

        # Morton serialization is performed once; inverse restores original order.
        xyz0, feat0, inverse = _morton_sort(xyz, feat0)
        feat0 = self._run_conv_blocks(self.enc0, feat0, xyz0)

        xyz1, pooled1 = _pair_pool(xyz0, feat0)
        feat1 = self.down1(pooled1)
        feat1 = self._run_conv_blocks(self.enc1, feat1, xyz1)

        xyz2, pooled2 = _pair_pool(xyz1, feat1)
        feat2 = self.down2(pooled2)
        feat2 = self._run_conv_blocks(self.enc2, feat2, xyz2)

        xyz3, pooled3 = _pair_pool(xyz2, feat2)
        feat3 = self.down3(pooled3)
        feat3 = self._run_attn_blocks(self.enc3, feat3, xyz3)

        xyz4, pooled4 = _pair_pool(xyz3, feat3)
        feat4 = self.down4(pooled4)
        feat4 = self._run_attn_blocks(self.enc4, feat4, xyz4)

        feat3d = self._unpool(feat4, feat3, self.up3, self.up_norm3)
        feat2d = self._unpool(feat3d, feat2, self.up2, self.up_norm2)
        feat1d = self._unpool(feat2d, feat1, self.up1, self.up_norm1)
        feat0d = self._unpool(feat1d, feat0, self.up0, self.up_norm0)

        # Restore the original point order.
        feat0d = _gather_points(feat0d, inverse)
        offsets = self.head(feat0d).transpose(1, 2).contiguous()
        return offsets


# ---------------------------------------------------------------------------
# PointeNet MGE/MLGA adaptation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _fps_indices(xyz, npoint):
    """
    Pure-PyTorch farthest-point sampling.
    xyz: [B,N,3] -> indices [B,npoint].
    """
    b, n, _ = xyz.shape
    npoint = min(int(npoint), n)
    centroids = torch.zeros(b, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((b, n), float("inf"), device=xyz.device, dtype=xyz.dtype)
    center = xyz.mean(dim=1, keepdim=True)
    farthest = ((xyz - center) ** 2).sum(dim=-1).argmax(dim=1)
    batch = torch.arange(b, device=xyz.device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)
        dist = ((xyz - centroid) ** 2).sum(dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(dim=1)
    return centroids


@torch.no_grad()
def _chunked_knn(query, support, k, chunk_size=256):
    """
    Memory-bounded exact kNN using torch.cdist.
    query: [B,M,3], support: [B,N,3] -> indices [B,M,k], distances [B,M,k].
    """
    b, m, _ = query.shape
    n = support.shape[1]
    k = min(int(k), n)
    idx_parts, dist_parts = [], []
    for start in range(0, m, chunk_size):
        q = query[:, start:start + chunk_size, :]
        dist = torch.cdist(q.float(), support.float(), p=2)
        d, idx = torch.topk(dist, k=k, dim=-1, largest=False, sorted=True)
        idx_parts.append(idx)
        dist_parts.append(d)
    return torch.cat(idx_parts, dim=1), torch.cat(dist_parts, dim=1)


class _PointMLP(nn.Module):
    def __init__(self, in_channels, out_channels, hidden=None):
        super().__init__()
        hidden = int(hidden or out_channels)
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class _PointeMGEStage(nn.Module):
    """One hierarchical MGE/MLGA set-abstraction stage."""
    def __init__(self, in_channels, out_channels, k_neighbors=16):
        super().__init__()
        self.k_neighbors = int(k_neighbors)
        self.pos_proj = _PointMLP(6, out_channels, out_channels)
        self.pair_proj = _PointMLP(in_channels * 2, out_channels, out_channels)
        self.normal_proj = _PointMLP(3, out_channels, max(out_channels // 2, 16))
        self.curvature_proj = _PointMLP(3, out_channels, max(out_channels // 2, 16))
        def make_post():
            return nn.Sequential(
                nn.Linear(out_channels, out_channels * 2),
                nn.LayerNorm(out_channels * 2),
                nn.GELU(),
                nn.Linear(out_channels * 2, out_channels),
                nn.LayerNorm(out_channels),
                nn.GELU(),
            )

        # Keep spatial encoding and final branch fusion as separate mappings.
        self.spatial_post = make_post()
        self.fusion_post = make_post()
        # Per-point, per-channel adaptive weighting over spatial, normal and
        # curvature branches. Zero initialization starts from equal weights.
        self.branch_gate = nn.Sequential(
            nn.Linear(out_channels * 3, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
            nn.Linear(out_channels, out_channels * 3),
        )
        nn.init.zeros_(self.branch_gate[-1].weight)
        nn.init.zeros_(self.branch_gate[-1].bias)

    def forward(self, xyz, feat, n_centers):
        # xyz [B,N,3], feat [B,N,Cin]
        center_idx = _fps_indices(xyz, min(int(n_centers), xyz.shape[1]))
        center_xyz = _gather_points(xyz, center_idx)
        center_feat = _gather_points(feat, center_idx)
        knn_idx, _ = _chunked_knn(center_xyz, xyz, self.k_neighbors)
        grouped_xyz = _gather_points(xyz, knn_idx)
        grouped_feat = _gather_points(feat, knn_idx)

        delta = grouped_xyz - center_xyz.unsqueeze(2)
        delta_mean = delta.mean(dim=2, keepdim=True)
        delta_std = delta.std(dim=2, keepdim=True, unbiased=False).clamp_min(1e-5)
        delta_norm = (delta - delta_mean) / delta_std
        pos_code = torch.cat(
            [torch.sin(math.pi * delta_norm), torch.cos(math.pi * delta_norm)],
            dim=-1,
        )
        pos_emb = self.pos_proj(pos_code)

        center_expand = center_feat.unsqueeze(2).expand_as(grouped_feat)
        pair_feat = self.pair_proj(torch.cat([center_expand, grouped_feat], dim=-1))
        spatial_neighbour = (pair_feat + pos_emb) * torch.sigmoid(pos_emb)
        spatial_feat = self.spatial_post(spatial_neighbour.amax(dim=2))

        # Local covariance -> pseudo-normal and normalized curvature eigenvalues.
        with torch.no_grad():
            local_center = grouped_xyz.mean(dim=2, keepdim=True)
            local_delta = grouped_xyz - local_center
            cov = torch.matmul(local_delta.transpose(-1, -2), local_delta)
            cov = cov / max(grouped_xyz.shape[2], 1)
            eigvals, eigvecs = torch.linalg.eigh(cov.float())
            eigvals = eigvals.clamp_min(1e-8)
            curvature = eigvals / eigvals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            pseudo_normal = eigvecs[..., 0]
            max_axis = pseudo_normal.abs().argmax(dim=-1, keepdim=True)
            sign = torch.gather(pseudo_normal, -1, max_axis).sign()
            pseudo_normal = pseudo_normal * torch.where(sign == 0, 1.0, sign)
            curvature = curvature.to(feat.dtype)
            pseudo_normal = pseudo_normal.to(feat.dtype)

        normal_feat = self.normal_proj(pseudo_normal)
        curvature_feat = self.curvature_proj(curvature)
        # [B,M,3,C]: each point obtains its own channel-wise branch weights.
        branches = torch.stack(
            [spatial_feat, curvature_feat, normal_feat], dim=2
        )
        gate_input = branches.reshape(
            branches.shape[0], branches.shape[1], -1
        )
        gate = self.branch_gate(gate_input).reshape_as(branches)
        weights = torch.softmax(gate, dim=2)
        fused = (branches * weights).sum(dim=2)
        return center_xyz, self.fusion_post(fused)


def _three_nn_interpolate(query_xyz, support_xyz, support_feat):
    """Inverse-distance 3-NN interpolation from support points to query points."""
    idx, dist = _chunked_knn(query_xyz, support_xyz, k=3)
    neighbour_feat = _gather_points(support_feat, idx)
    inv = 1.0 / dist.clamp_min(1e-8)
    weight = inv / inv.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return (neighbour_feat * weight.unsqueeze(-1)).sum(dim=2)


class PointeNetMGEOffset(nn.Module):
    """
    Hierarchical pure-PyTorch MGE/MLGA adaptation based on PointeNet (2024),
    converted to point-wise centre-offset regression.

    This implementation retains the paper's central geometric encoding ideas:
    FPS, kNN, relative positional encoding, covariance-derived pseudo-normal
    and curvature, and channel-wise MAA. It uses a three-level point hierarchy
    and feature propagation to return one offset for every input point.

    It is not the full official ShapeNetPart model: the original task-specific
    segmentation decoder and optional driving-specific DSE are replaced by
    this project's dense offset-regression head.
    """
    def __init__(
        self,
        args=None,
        output_dim=3,
        input_dim=None,
        num_centers=(768, 192, 48),
        k_neighbors=20,
    ):
        super().__init__()
        self.input_dim = int(input_dim or _get_arg(args, "input_dim", 6))
        if output_dim != 3:
            raise ValueError("This offset-regression adapter expects output_dim=3.")
        if isinstance(num_centers, int):
            num_centers = (num_centers, max(num_centers // 4, 1), max(num_centers // 16, 1))
        self.num_centers = tuple(int(v) for v in num_centers)
        if len(self.num_centers) != 3:
            raise ValueError("num_centers must contain three hierarchy sizes.")
        self.k_neighbors = int(k_neighbors)

        # Input features are normals when available; otherwise XYZ is used.
        self.input_proj = nn.Sequential(
            nn.Linear(self.input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        c1, c2, c3 = 96, 192, 384
        self.mge1 = _PointeMGEStage(64, c1, self.k_neighbors)
        self.mge2 = _PointeMGEStage(c1, c2, self.k_neighbors)
        self.mge3 = _PointeMGEStage(c2, c3, self.k_neighbors)

        # PointNet++-style feature propagation with skip connections.
        self.fp2 = nn.Sequential(
            nn.Linear(c3 + c2, c2 * 2),
            nn.LayerNorm(c2 * 2),
            nn.GELU(),
            nn.Linear(c2 * 2, c2),
            nn.LayerNorm(c2),
            nn.GELU(),
        )
        self.fp1 = nn.Sequential(
            nn.Linear(c2 + c1, c1 * 2),
            nn.LayerNorm(c1 * 2),
            nn.GELU(),
            nn.Linear(c1 * 2, c1),
            nn.LayerNorm(c1),
            nn.GELU(),
        )
        self.fp0 = nn.Sequential(
            nn.Linear(c1 + 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_dim),
        )

    def _prepare_input_features(self, x):
        xyz = x[:, :3, :].transpose(1, 2).contiguous()

        # Normalize XYZ only for the feature stem; keep the original metric
        # coordinates for FPS, KNN and offset geometry. Other channels (e.g.
        # normals) are preserved and jointly projected with normalized XYZ.
        xyz_center = xyz.mean(dim=1, keepdim=True)
        xyz_radius = torch.linalg.vector_norm(
            xyz - xyz_center, dim=-1
        ).amax(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        xyz_feature = (xyz - xyz_center) / xyz_radius

        raw_feat = x.transpose(1, 2).contiguous().clone()
        raw_feat[..., :3] = xyz_feature
        return xyz, self.input_proj(raw_feat)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("Expected input [B,C,N].")
        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} input channels, got {x.shape[1]}.")

        xyz0, feat0 = self._prepare_input_features(x)

        xyz1, feat1 = self.mge1(xyz0, feat0, self.num_centers[0])
        xyz2, feat2 = self.mge2(xyz1, feat1, self.num_centers[1])
        xyz3, feat3 = self.mge3(xyz2, feat2, self.num_centers[2])

        up2 = _three_nn_interpolate(xyz2, xyz3, feat3)
        dec2 = self.fp2(torch.cat([up2, feat2], dim=-1))

        up1 = _three_nn_interpolate(xyz1, xyz2, dec2)
        dec1 = self.fp1(torch.cat([up1, feat1], dim=-1))

        up0 = _three_nn_interpolate(xyz0, xyz1, dec1)
        dec0 = self.fp0(torch.cat([up0, feat0], dim=-1))

        offsets = self.head(dec0).transpose(1, 2).contiguous()
        return offsets


if __name__ == "__main__":
    # Lightweight smoke test. Use N=128 here; project training uses N=4096.
    torch.manual_seed(1)
    x = torch.randn(2, 6, 128)
    x[:, :3, :] = x[:, :3, :] * 0.1

    models = [
        LitePTDenseOffset(input_dim=6, output_dim=3),
        PointeNetMGEOffset(input_dim=6, output_dim=3, num_centers=(128, 32, 8), k_neighbors=12),
    ]
    for model in models:
        y = model(x)
        assert y.shape == (2, 3, 128), (type(model).__name__, y.shape)
        loss = y.square().mean()
        loss.backward()
        print(type(model).__name__, "output:", tuple(y.shape),
              "params(M):", sum(p.numel() for p in model.parameters()) / 1e6)
