import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
# ==========================================
# Graph utilities.
# ==========================================

def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx

def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    
    if idx is None:
        idx = knn(x, k=k)
    
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)
 
    _, num_dims, _ = x.size()
    x = x.transpose(2, 1).contiguous()   
    feature = x.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    
    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
    return feature

# ==========================================
# RepSurf and attention modules.
# ==========================================

class UmbrellaSurf(nn.Module):
    """Extract local surface geometry from umbrella-style relative offsets."""
    def __init__(self, k=20):
        super(UmbrellaSurf, self).__init__()
        self.k = k

    def forward(self, x):
        # Input x contains XYZ coordinates with shape (B, 3, N).
        batch_size, num_dims, num_points = x.size()
        idx = knn(x, k=self.k)
        
        idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points
        idx = (idx + idx_base).view(-1)
        
        pos = x.transpose(2, 1).contiguous()
        neighbor_pos = pos.view(batch_size * num_points, -1)[idx, :].view(batch_size, num_points, self.k, num_dims)
        
        # Compute neighbourhood coordinates relative to the centre point.
        relative_pos = neighbor_pos - pos.unsqueeze(2) # [B, N, K, 3]
        
        # Extract the mean and standard deviation of the relative geometry.
        # These statistics describe changes in local surface geometry.
        feat_mean = relative_pos.mean(dim=2) # [B, N, 3]
        feat_std = relative_pos.std(dim=2)   # [B, N, 3]
        
        return torch.cat([feat_mean, feat_std], dim=-1).transpose(2, 1) # [B, 6, N]

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio=8):
        super(ChannelAttention, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // ratio, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // ratio, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.mlp(torch.mean(x, dim=2))
        max_out = self.mlp(torch.max(x, dim=2)[0])
        scale = self.sigmoid(avg_out + max_out).unsqueeze(2)
        return x * scale + x

class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SpatialSelfAttention, self).__init__()
        self.query_conv = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x):
        B, C, N = x.size()
        proj_query = self.query_conv(x).permute(0, 2, 1)
        proj_key = self.key_conv(x)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        out = torch.bmm(self.value_conv(x), attention.permute(0, 2, 1))
        return self.gamma * out + x

# ==========================================
# Convolution blocks.
# ==========================================

class EdgeConv(nn.Module):
    def __init__(self, in_channels, out_channels, k):
        super(EdgeConv, self).__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )
    def forward(self, x):
        feature = get_graph_feature(x, k=self.k)
        x_out = self.conv(feature)
        return x_out.max(dim=-1, keepdim=False)[0]

class MSEdgeConv(nn.Module):
    def __init__(self, in_channels, out_channels, k_local, k_global):
        super(MSEdgeConv, self).__init__()
        self.k_local = k_local
        self.k_global = k_global
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )
    def forward(self, x):
        x_local = get_graph_feature(x, k=self.k_local).max(dim=-1, keepdim=True)[0]
        x_global = get_graph_feature(x, k=self.k_global).max(dim=-1, keepdim=True)[0]
        return self.conv(torch.cat((x_local, x_global), dim=1)).squeeze(-1)

# ==========================================
# MSA-DGCNN and its optional RepSurf branch.
# ==========================================

class MSA_DGCNN(nn.Module):
    def __init__(self, args, k_local=20, k_global=40, output_dim=3):
        super(MSA_DGCNN, self).__init__()
        self.args = args
        self.k_local = k_local
        self.k_global = k_global
        
        # Read the architecture switches.
        self.use_ms = getattr(args, 'use_ms', True)
        self.use_att = getattr(args, 'use_att', True)
        self.use_repsurf = getattr(args, 'use_repsurf', False) # Enable RepSurf when requested.
        
        # Configure the input channels.
        # RepSurf adds six surface geometry channels.
        self.base_input_dim = getattr(args, 'input_dim', 6)
        actual_input_dim = self.base_input_dim + 6 if self.use_repsurf else self.base_input_dim

        if self.use_repsurf:
            self.repsurf = UmbrellaSurf(k=k_local)

        if self.use_ms:
            ConvLayer = MSEdgeConv
            conv_args = {'k_local': k_local, 'k_global': k_global}
        else:
            ConvLayer = EdgeConv
            conv_args = {'k': k_local}
        
        # Use the resulting effective channel count in the first layer.
        self.conv1 = ConvLayer(actual_input_dim, 64, **conv_args)
        if self.use_att: self.ca1 = ChannelAttention(64)
        
        self.conv2 = ConvLayer(64, 64, **conv_args)
        if self.use_att: self.ca2 = ChannelAttention(64)
        
        self.conv3 = ConvLayer(64, 128, **conv_args)
        if self.use_att: self.ca3 = ChannelAttention(128)
        
        self.conv4 = ConvLayer(128, 256, **conv_args)
        if self.use_att: self.ca4 = ChannelAttention(256)
        
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2)
        )
        if self.use_att: self.ssa = SpatialSelfAttention(1024)
        
        self.decoder = nn.Sequential(
            nn.Conv1d(1024 + 512, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(512, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Conv1d(256, 128, 1, bias=False), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Conv1d(128, output_dim, 1, bias=False)
        )

    def forward(self, x):
        # Prepare the base input channels.
        if x.size(1) > self.base_input_dim:
            x = x[:, :self.base_input_dim, :]
        
        B, _, N = x.shape

        # Augment the input with RepSurf features.
        if self.use_repsurf:
            xyz = x[:, :3, :] # Use XYZ coordinates to compute the surface features.
            rs_feat = self.repsurf(xyz)
            x = torch.cat([x, rs_feat], dim=1) # Concatenate the surface features and input.

        # Backbone
        x1 = self.conv1(x)
        if self.use_att: x1 = self.ca1(x1)
        x2 = self.conv2(x1)
        if self.use_att: x2 = self.ca2(x2)
        x3 = self.conv3(x2)
        if self.use_att: x3 = self.ca3(x3)
        x4 = self.conv4(x3)
        if self.use_att: x4 = self.ca4(x4)
        
        x_concat = torch.cat([x1, x2, x3, x4], dim=1)
        x_global = self.conv5(x_concat)
        if self.use_att: x_global = self.ssa(x_global)
        
        # Fuse features and predict point displacements.
        x_global_vec = x_global.max(dim=-1, keepdim=True)[0].repeat(1, 1, N)
        x_final = torch.cat((x_global_vec, x1, x2, x3, x4), dim=1)
        
        return self.decoder(x_final)

# ==========================================
# ==========================================
# DGCNN baseline for comparison.
# ==========================================
class DGCNN(nn.Module):
    def __init__(self, args, k=20, output_dim=3):
        super().__init__()
        self.input_dim = getattr(args, 'input_dim', 6)
        self.k = k
        self.conv1 = EdgeConv(self.input_dim, 64, k)
        self.conv2 = EdgeConv(64, 64, k)
        self.conv3 = EdgeConv(64, 128, k)
        self.conv4 = EdgeConv(128, 256, k)
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, 1024, 1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2)
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(1024 + 512, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(512, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Conv1d(256, 128, 1, bias=False), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Conv1d(128, output_dim, 1, bias=False)
        )

    def forward(self, x):
        if x.size(1) > self.input_dim: x = x[:, :self.input_dim, :]
        B, C, N = x.shape
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        x_global = self.conv5(torch.cat([x1, x2, x3, x4], dim=1))
        x_global_vec = x_global.max(dim=-1, keepdim=True)[0].repeat(1, 1, N)
        return self.decoder(torch.cat((x_global_vec, x1, x2, x3, x4), dim=1))

# ==========================================
# Point Cloud Transformer with the shared argument interface.
# ==========================================
class PCT(nn.Module):
    def __init__(self, args, output_dim=3): # Expose output_dim as a constructor argument.
        super().__init__()
        input_dim = getattr(args, 'input_dim', 6)
        self.conv1 = nn.Sequential(nn.Conv1d(input_dim, 64, 1), nn.BatchNorm1d(64), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU())
        self.oa1 = nn.MultiheadAttention(128, 4, batch_first=True)
        self.oa2 = nn.MultiheadAttention(128, 4, batch_first=True)
        self.fc = nn.Sequential(
            nn.Conv1d(256, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, output_dim, 1)
        )

    def forward(self, x):
        # Keep the PCT input width consistent with args.input_dim.
        base_dim = self.conv1[0].in_channels
        if x.size(1) > base_dim: x = x[:, :base_dim, :]
        
        x = self.conv1(x)
        x = self.conv2(x)
        x_att = x.permute(0, 2, 1)
        a1, _ = self.oa1(x_att, x_att, x_att)
        x1 = x_att - a1
        a2, _ = self.oa2(x1, x1, x1)
        x2 = x1 - a2
        x_final = torch.cat([x1, x2], dim=-1).permute(0, 2, 1)
        return self.fc(x_final)
    
    # ==========================================
# RS-CNN: Relation-Shape Conv
# Relation-Shape CNN, Liu et al., CVPR 2019.
# ==========================================

class RSConvPyTorch(nn.Module):
    """Relation-Shape convolution using standard PyTorch tensor operations."""
    def __init__(self, in_channel, out_channel, hidden_channel=16):
        super(RSConvPyTorch, self).__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        
        # Map each 10-dimensional geometric relation to modulation weights.
        self.mapping = nn.Sequential(
            nn.Linear(10, hidden_channel),
            nn.BatchNorm1d(hidden_channel),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channel, in_channel),
            nn.BatchNorm1d(in_channel),
            nn.ReLU(inplace=True)
        )
        self.w_out = nn.Sequential(
            nn.Conv1d(in_channel, out_channel, kernel_size=1),
            nn.BatchNorm1d(out_channel),
            nn.ReLU(inplace=True)
        )

    def forward(self, xyz, features, k=20):
        B, _, N = xyz.shape
        # Find nearest neighbours with PyTorch.
        dist = torch.sum(xyz.permute(0, 2, 1)**2, dim=-1, keepdim=True) + \
               torch.sum(xyz**2, dim=1, keepdim=True) - \
               2 * torch.bmm(xyz.permute(0, 2, 1), xyz)
        _, idx = dist.topk(k, dim=-1, largest=False, sorted=False) # [B, N, k]
        
        # Construct the original 10-dimensional local relation representation.
        xyz_trans = xyz.permute(0, 2, 1).contiguous()
        idx_base = torch.arange(0, B, device=xyz.device).view(-1, 1, 1) * N
        idx = (idx + idx_base).view(-1)
        
        xyz_neighbors = xyz_trans.view(-1, 3)[idx].view(B, N, k, 3) # [B, N, k, 3]
        xyz_center = xyz_trans.unsqueeze(2).expand(-1, -1, k, -1)     # [B, N, k, 3]
        
        xyz_diff = xyz_center - xyz_neighbors
        euclidean_dist = torch.norm(xyz_diff, dim=-1, keepdim=True)
        
        # Concatenate neighbour coordinates, centre coordinates, relative coordinates and distance.
        relation = torch.cat([xyz_neighbors, xyz_center, xyz_diff, euclidean_dist], dim=-1) # [B, N, k, 10]
        
        # Predict geometry-dependent modulation weights.
        relation = relation.view(-1, 10)
        weights = self.mapping(relation).view(B, N, k, self.in_channel).permute(0, 3, 1, 2) # [B, C_in, N, k]
        
        # Extract neighbourhood features and apply the geometry weights.
        feat_trans = features.permute(0, 2, 1).contiguous()
        feat_neighbors = feat_trans.view(-1, self.in_channel)[idx].view(B, N, k, self.in_channel).permute(0, 3, 1, 2)
        
        # Multiply element-wise and aggregate neighbours.
        modulated_feat = feat_neighbors * weights
        aggregated_feat = torch.max(modulated_feat, dim=-1)[0] # [B, C_in, N]
        
        return self.w_out(aggregated_feat)

class RSCNN(nn.Module):
    """RS-CNN adapted to point-wise sandbag instance segmentation."""
    def __init__(self, output_dim=3, k=20):
        super(RSCNN, self).__init__()
        self.k = k
        
        # Extract local relation features at successive layers.
        self.conv1 = RSConvPyTorch(in_channel=3, out_channel=64)
        self.conv2 = RSConvPyTorch(in_channel=64, out_channel=128)
        self.conv3 = RSConvPyTorch(in_channel=128, out_channel=256)
        self.conv4 = RSConvPyTorch(in_channel=256, out_channel=512)
        
        self.global_conv = nn.Sequential(
            nn.Conv1d(512, 1024, kernel_size=1),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True)
        )
        
        # Predict centre offsets for the sandbag points.
        self.decoder = nn.Sequential(
            nn.Conv1d(1024 + 512 + 128, 512, kernel_size=1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 256, kernel_size=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, output_dim, kernel_size=1)
        )

    def forward(self, x):
        # Input x contains sandbag coordinates with shape (B, 3, 4096).
        xyz = x[:, :3, :]
        
        x1 = self.conv1(xyz, xyz, k=self.k)
        x2 = self.conv2(xyz, x1, k=self.k)
        x3 = self.conv3(xyz, x2, k=self.k)
        x4 = self.conv4(xyz, x3, k=self.k)
        
        x_global = self.global_conv(x4)
        x_global_max = torch.max(x_global, dim=-1, keepdim=True)[0]
        x_global_expand = x_global_max.expand(-1, -1, x.shape[-1])
        
        feat_fusion = torch.cat([x_global_expand, x4, x2], dim=1)
        pred_offsets = self.decoder(feat_fusion)
        return pred_offsets # Return point offsets with shape (B, 3, 4096).
    

    # ==========================================
# ============================================================================
# Paper-faithful PointWeb and PointNet++ adaptations for centre-offset regression
# ============================================================================
# PointNet++ reference:
# Qi et al., NeurIPS 2017, semantic scene-labeling SSG architecture.
# PointWeb reference:
# Zhao et al., CVPR 2019, official PointWeb SA + AFA + FP architecture.
#
# Input : [B, input_dim, N], XYZ first; optional normals in channels 3:6.
# Output: [B, 3, N], point-wise centre offsets for CenterOffsetLoss.
#
# All point operators below are pure PyTorch / NumPy. This avoids the original
# repositories' custom CUDA pointops / TensorFlow operators, making the models
# usable in the project's Windows environment. FPS remains exact greedy FPS;
# the PointWeb AFA equations and the PointNet++ SA/FP hierarchy are preserved.
# The original semantic-classification heads are replaced by a 3-D offset head.

import numpy as np


def square_distance(src, dst):
    """Squared Euclidean distance: src [B,N,3], dst [B,M,3] -> [B,N,M]."""
    dist = -2.0 * torch.bmm(src, dst.transpose(1, 2))
    dist = dist + (src ** 2).sum(dim=-1, keepdim=True)
    dist = dist + (dst ** 2).sum(dim=-1).unsqueeze(1)
    return dist.clamp_min_(0.0)


def index_points(points, idx):
    """Gather points/features with idx [B,S] or [B,S,K]."""
    b = points.shape[0]
    batch_shape = (b,) + (1,) * (idx.ndim - 1)
    batch_idx = torch.arange(b, device=points.device).view(batch_shape).expand_as(idx)
    return points[batch_idx, idx]


@torch.no_grad()
def furthest_point_sample(xyz, npoint):
    """Exact greedy FPS. CPU NumPy implementation avoids thousands of tiny GPU launches."""
    b, n, _ = xyz.shape
    npoint = min(max(int(npoint), 1), n)
    if npoint == n:
        return torch.arange(n, device=xyz.device, dtype=torch.long).view(1, n).expand(b, -1)

    xyz_np = xyz.detach().float().cpu().numpy()
    sampled = np.empty((b, npoint), dtype=np.int64)
    for batch_id in range(b):
        cloud = xyz_np[batch_id]
        cloud_center = cloud.mean(axis=0, keepdims=True)
        initial_dist = np.sum((cloud - cloud_center) ** 2, axis=1)
        farthest = int(np.argmax(initial_dist))
        min_dist = np.full((n,), np.inf, dtype=np.float32)
        for i in range(npoint):
            sampled[batch_id, i] = farthest
            delta = cloud - cloud[farthest:farthest + 1]
            dist = np.sum(delta * delta, axis=1)
            np.minimum(min_dist, dist, out=min_dist)
            farthest = int(np.argmax(min_dist))
    return torch.from_numpy(sampled).to(device=xyz.device, dtype=torch.long)


def _query_topk(query_xyz, support_xyz, nsample, radius=None, chunk_size=128):
    """Chunked kNN / ball query. Returns [B,S,K] indices."""
    b, s, _ = query_xyz.shape
    n = support_xyz.shape[1]
    k = min(max(int(nsample), 1), n)
    out = []
    radius_sq = None if radius is None else float(radius) ** 2

    for start in range(0, s, chunk_size):
        q = query_xyz[:, start:start + chunk_size, :]
        dist = square_distance(q, support_xyz)
        if radius_sq is None:
            _, idx = torch.topk(dist, k=k, dim=-1, largest=False, sorted=True)
        else:
            masked = dist.masked_fill(dist > radius_sq, float('inf'))
            selected_dist, idx = torch.topk(masked, k=k, dim=-1, largest=False, sorted=True)
            invalid = ~torch.isfinite(selected_dist)
            if invalid.any():
                nearest = torch.argmin(dist, dim=-1, keepdim=True)
                first_valid = idx[..., :1]
                has_valid = torch.isfinite(selected_dist[..., :1])
                fill_idx = torch.where(has_valid, first_valid, nearest)
                idx = torch.where(invalid, fill_idx.expand_as(idx), idx)
        if k < nsample:
            pad = idx[..., :1].expand(*idx.shape[:-1], nsample - k)
            idx = torch.cat([idx, pad], dim=-1)
        out.append(idx)
    return torch.cat(out, dim=1)


def query_ball_point(radius, nsample, xyz, new_xyz):
    """PointNet++ radius query with nearest-point padding when a ball is sparse."""
    return _query_topk(new_xyz, xyz, nsample, radius=radius)


def knn_point(nsample, xyz, new_xyz):
    """PointWeb kNN grouping. xyz [B,N,3], new_xyz [B,S,3]."""
    return _query_topk(new_xyz, xyz, nsample, radius=None)


class PointNetSetAbstraction(nn.Module):
    """PointNet++ single-scale Set Abstraction (FPS + ball query + mini-PointNet)."""
    def __init__(self, npoint, radius, nsample, in_channel, mlp):
        super().__init__()
        self.npoint = int(npoint)
        self.radius = float(radius)
        self.nsample = int(nsample)
        last_channel = int(in_channel) + 3  # relative XYZ is always included
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1, bias=False))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(self, xyz, points):
        # xyz [B,3,N], points [B,C,N] or None
        xyz_t = xyz.transpose(1, 2).contiguous()
        points_t = points.transpose(1, 2).contiguous() if points is not None else None
        fps_idx = furthest_point_sample(xyz_t, self.npoint)
        new_xyz = index_points(xyz_t, fps_idx)
        group_idx = query_ball_point(self.radius, self.nsample, xyz_t, new_xyz)
        grouped_xyz = index_points(xyz_t, group_idx)
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)
        if points_t is not None:
            grouped_points = index_points(points_t, group_idx)
            new_points = torch.cat([grouped_xyz, grouped_points], dim=-1)
        else:
            new_points = grouped_xyz

        new_points = new_points.permute(0, 3, 1, 2).contiguous()
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)), inplace=True)
        new_points = torch.max(new_points, dim=-1)[0]
        return new_xyz.transpose(1, 2).contiguous(), new_points


class PointNetFeaturePropagation(nn.Module):
    """PointNet++ 3-NN inverse-distance interpolation + shared pointwise MLP."""
    def __init__(self, in_channel, mlp, last_activation=True):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        self.last_activation = bool(last_activation)
        last_channel = int(in_channel)
        for i, out_channel in enumerate(mlp):
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1, bias=not (i < len(mlp) - 1 or self.last_activation)))
            if i < len(mlp) - 1 or self.last_activation:
                self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        # xyz1 [B,3,N] (dense), xyz2 [B,3,S] (sparse)
        xyz1_t = xyz1.transpose(1, 2).contiguous()
        xyz2_t = xyz2.transpose(1, 2).contiguous()
        n = xyz1_t.shape[1]
        s = xyz2_t.shape[1]

        if s == 1:
            interpolated = points2.expand(-1, -1, n)
        else:
            interpolated_chunks = []
            for start in range(0, n, 512):
                q = xyz1_t[:, start:start + 512, :]
                dist = square_distance(q, xyz2_t)
                k = min(3, s)
                dists, idx = torch.topk(dist, k=k, dim=-1, largest=False, sorted=True)
                inv_dist = 1.0 / (dists + 1e-10)
                weight = inv_dist / inv_dist.sum(dim=-1, keepdim=True).clamp_min(1e-10)
                points2_t = points2.transpose(1, 2).contiguous()
                grouped = index_points(points2_t, idx)
                interpolated_chunk = (grouped * weight.unsqueeze(-1)).sum(dim=2)
                interpolated_chunks.append(interpolated_chunk)
            interpolated = torch.cat(interpolated_chunks, dim=1).transpose(1, 2).contiguous()

        new_points = torch.cat([points1, interpolated], dim=1) if points1 is not None else interpolated
        bn_index = 0
        for i, conv in enumerate(self.mlp_convs):
            new_points = conv(new_points)
            has_bn = i < len(self.mlp_convs) - 1 or self.last_activation
            if has_bn:
                new_points = self.mlp_bns[bn_index](new_points)
                bn_index += 1
                new_points = F.relu(new_points, inplace=True)
        return new_points


class PointNet2(nn.Module):
    """PointNet++ SSG semantic-scene segmentation backbone adapted to 3-D offsets.

    Uses the paper's four-level scene-labeling hierarchy (1024/256/64/16
    centroids) and four feature-propagation levels. The original class-score
    output is replaced with three offset channels. Input normals are used when
    input_dim=6; with input_dim=3, the network operates on XYZ only.
    """
    def __init__(self, args=None, output_dim=3, input_dim=None):
        super().__init__()
        if isinstance(args, int):  # backward compatibility with PointNet2(3)
            output_dim, args = int(args), None
        self.input_dim = int(input_dim or getattr(args, 'input_dim', 6))
        if self.input_dim not in (3, 6):
            raise ValueError('PointNet2 input_dim must be 3 (XYZ) or 6 (XYZ+normal).')
        if output_dim != 3:
            raise ValueError('Centre-offset regression requires output_dim=3.')
        feature_dim = self.input_dim - 3

        # PointNet++ paper, semantic scene labeling SSG configuration.
        self.sa1 = PointNetSetAbstraction(1024, 0.1, 32, feature_dim, [32, 32, 64])
        self.sa2 = PointNetSetAbstraction(256, 0.2, 32, 64, [64, 64, 128])
        self.sa3 = PointNetSetAbstraction(64, 0.4, 32, 128, [128, 128, 256])
        self.sa4 = PointNetSetAbstraction(16, 0.8, 32, 256, [256, 256, 512])

        self.fp4 = PointNetFeaturePropagation(512 + 256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(256 + 128, [256, 256])
        self.fp2 = PointNetFeaturePropagation(256 + 64, [256, 128])
        # Last FP layer directly predicts XYZ offsets, as the paper's last FP
        # layer directly predicts per-point semantic scores.
        self.fp1 = PointNetFeaturePropagation(128 + feature_dim, [128, 128, 128, 128, output_dim], last_activation=False)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f'Expected [B,C,N], got {tuple(x.shape)}')
        if x.shape[1] != self.input_dim:
            raise ValueError(f'PointNet2 expects {self.input_dim} channels, got {x.shape[1]}.')
        xyz = x[:, :3, :].contiguous()
        points = x[:, 3:, :].contiguous() if self.input_dim > 3 else None

        l1_xyz, l1_points = self.sa1(xyz, points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(xyz, l1_xyz, points, l1_points)
        return l0_points.contiguous()


class AdaptiveFeatureAdjustment(nn.Module):
    """PointWeb AFA: channel-wise impact map over all point pairs in a local patch."""
    def __init__(self, channels, hidden=(32, 32)):
        super().__init__()
        layers = []
        last = int(channels)
        for width in hidden:
            layers.extend([
                nn.Conv2d(last, int(width), 1, bias=False),
                nn.BatchNorm2d(int(width)),
                nn.ReLU(inplace=True),
            ])
            last = int(width)
        # No sigmoid/softmax: the original AFA learns signed element-wise impacts.
        layers.append(nn.Conv2d(last, int(channels), 1, bias=True))
        self.impact_mlp = nn.Sequential(*layers)

    def forward(self, grouped_features):
        # grouped_features [B,C,S,K], with relative XYZ and optional normals.
        b, c, s, k = grouped_features.shape
        # For each local patch, build the full pairwise feature-difference map:
        # (Fi-Fj) for i!=j and Fi on the diagonal (self-impact).
        pair_base = grouped_features.permute(0, 2, 1, 3).reshape(b * s, c, k, 1)
        pair_base = pair_base.expand(-1, -1, -1, k)
        eye = torch.eye(k, device=grouped_features.device, dtype=grouped_features.dtype).view(1, 1, k, k)
        pair_diff = pair_base - pair_base.transpose(2, 3)
        pair_diff = pair_diff * (1.0 - eye) + pair_base * eye
        impact = self.impact_mlp(pair_diff)
        adjusted = (pair_diff * impact).sum(dim=-1)
        return adjusted.reshape(b, s, c, k).permute(0, 2, 1, 3).contiguous()


class PointWebSetAbstraction(nn.Module):
    """Official PointWeb SA block: FPS + kNN grouping + AFA + shared MLP + max pool."""
    def __init__(self, npoint, nsample, in_feature_dim, mlp, afa_hidden=(32, 32)):
        super().__init__()
        self.npoint = int(npoint)
        self.nsample = int(nsample)
        grouped_channels = int(in_feature_dim) + 3  # relative XYZ + point descriptors
        self.afa = AdaptiveFeatureAdjustment(grouped_channels, hidden=afa_hidden)

        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last = grouped_channels
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last, int(out_channel), 1, bias=False))
            self.mlp_bns.append(nn.BatchNorm2d(int(out_channel)))
            last = int(out_channel)

    def forward(self, xyz, points):
        xyz_t = xyz.transpose(1, 2).contiguous()
        points_t = points.transpose(1, 2).contiguous() if points is not None else None
        fps_idx = furthest_point_sample(xyz_t, self.npoint)
        new_xyz = index_points(xyz_t, fps_idx)
        group_idx = knn_point(self.nsample, xyz_t, new_xyz)
        grouped_xyz = index_points(xyz_t, group_idx) - new_xyz.unsqueeze(2)
        if points_t is not None:
            grouped_points = index_points(points_t, group_idx)
            grouped = torch.cat([grouped_xyz, grouped_points], dim=-1)
        else:
            grouped = grouped_xyz

        grouped = grouped.permute(0, 3, 1, 2).contiguous()
        grouped = grouped + self.afa(grouped)  # residual AFA, as in the official code
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            grouped = F.relu(bn(conv(grouped)), inplace=True)
        new_points = torch.max(grouped, dim=-1)[0]
        return new_xyz.transpose(1, 2).contiguous(), new_points


class PointWeb(nn.Module):
    """PointWeb CVPR'19 scene-segmentation architecture adapted to centre offsets.

    This is deliberately NOT the previous DGCNN+scalar-attention hybrid. It
    follows the paper/official implementation: four PointNet++-style SA levels,
    AFA immediately after each local kNN grouping, then four FP levels.
    The original semantic class head is replaced by a 3-channel offset head.
    The official PointWeb implementation uses 32 neighbours; ``k`` is retained
    only for API compatibility with the project's existing build_model call.
    """
    def __init__(self, args=None, k=20, output_dim=3, input_dim=None):
        super().__init__()
        self.input_dim = int(input_dim or getattr(args, 'input_dim', 6))
        if self.input_dim not in (3, 6):
            raise ValueError('PointWeb input_dim must be 3 (XYZ) or 6 (XYZ+normal).')
        if output_dim != 3:
            raise ValueError('Centre-offset regression requires output_dim=3.')
        feature_dim = self.input_dim - 3
        nsample = int(getattr(args, 'pointweb_nsample', 32)) if args is not None else 32

        # Official PointWeb segmentation configuration (Zhao et al., CVPR 2019).
        self.sa1 = PointWebSetAbstraction(1024, nsample, feature_dim, [32, 32, 64])
        self.sa2 = PointWebSetAbstraction(256, nsample, 64, [64, 64, 128])
        self.sa3 = PointWebSetAbstraction(64, nsample, 128, [128, 128, 256])
        self.sa4 = PointWebSetAbstraction(16, nsample, 256, [256, 256, 512])

        # FP order corresponds to SA4->SA3, SA3->SA2, SA2->SA1, SA1->input.
        self.fp4 = PointNetFeaturePropagation(512 + 256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(256 + 128, [256, 128])
        self.fp2 = PointNetFeaturePropagation(128 + 64, [128, 128])
        self.fp1 = PointNetFeaturePropagation(128 + feature_dim, [128, 128, 128])

        self.offset_head = nn.Sequential(
            nn.Conv1d(128, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Conv1d(128, output_dim, 1, bias=True),
        )

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f'Expected [B,C,N], got {tuple(x.shape)}')
        if x.shape[1] != self.input_dim:
            raise ValueError(f'PointWeb expects {self.input_dim} channels, got {x.shape[1]}.')
        xyz = x[:, :3, :].contiguous()
        points = x[:, 3:, :].contiguous() if self.input_dim > 3 else None

        l1_xyz, l1_points = self.sa1(xyz, points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(xyz, l1_xyz, points, l1_points)
        return self.offset_head(l0_points).contiguous()
