import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# Graph utilities.
# ==========================================

def knn(x, k):
    """Return K nearest-neighbour indices for x of shape (batch_size, num_dims, num_points). The indices have shape (batch_size, num_points, k)."""
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    
    idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
    return idx

def get_graph_feature(x, k=20, idx=None):
    """Construct the dynamic graph features used by EdgeConv."""
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    
    if idx is None:
        idx = knn(x, k=k)   # (batch_size, num_points, k)
    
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
  
    return feature # (Batch, 2*num_dims, Num_points, k)


# ==========================================
# Core building blocks.
# ==========================================

class MSEdgeConv(nn.Module):
    """Multi-scale edge convolution."""
    def __init__(self, in_channels, out_channels, k_local, k_global):
        super(MSEdgeConv, self).__init__()
        self.k_local = k_local
        self.k_global = k_global
        
        # Each EdgeConv produces 2 * in_dim channels. Concatenating both scales gives 4 * in_dim.
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x):
        # Extract local-scale features.
        x_local = get_graph_feature(x, k=self.k_local)
        x_local = x_local.max(dim=-1, keepdim=True)[0] 
        
        # Extract global-scale features.
        x_global = get_graph_feature(x, k=self.k_global)
        x_global = x_global.max(dim=-1, keepdim=True)[0] 
        
        # Fuse both scales.
        x_cat = torch.cat((x_local, x_global), dim=1) 
        x_out = self.conv(x_cat)
        x_out = x_out.squeeze(-1) 
        return x_out

class ChannelAttention(nn.Module):
    """Residual channel attention for feature selection."""
    def __init__(self, in_channels, ratio=8):
        super(ChannelAttention, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // ratio, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // ratio, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, N)
        avg_out = torch.mean(x, dim=2)      # (B, C)
        max_out = torch.max(x, dim=2)[0]    # (B, C)
        avg_out = self.mlp(avg_out)
        max_out = self.mlp(max_out)
        out = avg_out + max_out
        scale = self.sigmoid(out).unsqueeze(2) 
        return x * scale + x

# ------------------------------------------------------------------
# Relation reasoning module.
# This module implements spatial self-attention.
# Aggregate long-range relationships between observed points.
# ------------------------------------------------------------------
class RelationReasoningModule(nn.Module):
    def __init__(self, in_channels):
        super(RelationReasoningModule, self).__init__()
        self.query_conv = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """Map input features of shape (batch, channels, points) to context-enriched features of the same shape."""
        B, C, N = x.size()
        
        # Project features to the query and key space.
        proj_query = self.query_conv(x).permute(0, 2, 1) # (B, N, C/8)
        proj_key = self.key_conv(x)                      # (B, C/8, N)
        
        # Compute the point-affinity matrix.
        # Each energy entry represents the affinity between two points.
        energy = torch.bmm(proj_query, proj_key)         # (B, N, N)
        attention = self.softmax(energy)                 # (B, N, N)
        
        # Aggregate contextual information.
        proj_value = self.value_conv(x)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        
        # Add the residual.
        out = self.gamma * out + x
        return out

# ------------------------------------------------------------------
# Topness prediction head.
# Map geometric features to a Topness score.
# ------------------------------------------------------------------
class TopnessPredictionHead(nn.Module):
    def __init__(self, in_channels):
        super(TopnessPredictionHead, self).__init__()
        self.head = nn.Sequential(
            nn.Linear(in_channels, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),  # Apply dropout before the output.
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)  # Return a scalar logit.
        )

    def forward(self, x_vec):
        # x_vec: (B, C_global)
        return self.head(x_vec)

class HierarchicalTopologyMask(nn.Module):
    """Hierarchical Topology Mask."""
    def __init__(self, global_dim=1024, local_dim=1536):
        super(HierarchicalTopologyMask, self).__init__()
        self.mask_generator = nn.Sequential(
            nn.Conv1d(global_dim, global_dim // 4, kernel_size=1),
            nn.BatchNorm1d(global_dim // 4),
            nn.ReLU(),
            nn.Conv1d(global_dim // 4, local_dim, kernel_size=1),
            nn.Sigmoid() 
        )

    def forward(self, x_local, x_global_repeat):
        mask = self.mask_generator(x_global_repeat) 
        x_filtered = x_local * mask
        return x_filtered + x_local


# ==========================================
# TRD-Net multitask architecture.
# ==========================================

class MSA_DGCNN_MultiTask(nn.Module):
    def __init__(self, args, k_local=20, k_global=50):
        super(MSA_DGCNN_MultiTask, self).__init__()
        self.args = args
        self.input_dim = getattr(args, 'input_dim', 3) 
        
        conv_args = {'k_local': k_local, 'k_global': k_global}
        
        # --- Encoder (Backbone) ---
        # Extract local geometric features with channel attention.
        self.conv1 = MSEdgeConv(self.input_dim, 64, **conv_args)
        self.ca1 = ChannelAttention(64)
        
        self.conv2 = MSEdgeConv(64, 64, **conv_args)
        self.ca2 = ChannelAttention(64)
        
        self.conv3 = MSEdgeConv(64, 128, **conv_args)
        self.ca3 = ChannelAttention(128)
        
        self.conv4 = MSEdgeConv(128, 256, **conv_args)
        self.ca4 = ChannelAttention(256)
        
        # Aggregate global geometry.
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2)
        )
        
        # Use relation reasoning over the point features.
        # The reasoning module adds context before global pooling.
        self.relation_module = RelationReasoningModule(1024)

        # --- Hierarchical Topology Mask (HTM) ---
        self.htm = HierarchicalTopologyMask(global_dim=1024, local_dim=512)

        # --- Decoder (Split) ---
        # 1. Score Branch (Local + Global)
        self.score_decoder = nn.Sequential(
            nn.Conv1d(1536, 512, kernel_size=1, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(512, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(negative_slope=0.2)
        )

        # 2. Position Embedding & Angle Branch
        self.pos_embedding = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.angle_decoder = nn.Sequential(
            nn.Conv1d(1024 + 128 + 512, 512, kernel_size=1, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(512, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(negative_slope=0.2)
        )
        
        # --- Multi-Task Heads ---
        
        # Head 1: Grasp Quality Score
        self.score_head = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, 1, kernel_size=1, bias=True)
        )

        # Head 2: Grasp Angle
        self.angle_head = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, 18, kernel_size=1, bias=True)
        )

        # Head 3: Grasp Width (Regression)
        self.width_head = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, 1, kernel_size=1, bias=True) 
        )
        
        self.topness_head = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, 1, kernel_size=1, bias=True)
        )

        self.offset_head = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, 3, kernel_size=1, bias=True)
        )

    def forward(self, x):
        # x: (B, 3, N) or (B, C, N)
        if x.size(1) > self.input_dim:
            x = x[:, :self.input_dim, :]
            
        input_points = x 
        batch_size = x.size(0)
        num_points = x.size(2)

        # 1. Backbone Forward (Feature Extraction)
        # Refine the representation with channel attention.
        x1 = self.ca1(self.conv1(x))
        x2 = self.ca2(self.conv2(x1))
        x3 = self.ca3(self.conv3(x2))
        x4 = self.ca4(self.conv4(x3))
        
        # Multi-scale Fusion
        x_concat = torch.cat((x1, x2, x3, x4), dim=1) # (B, 512, N)

        # Compute the global relation features.
        # Project to 1024 channels.
        x_global = self.conv5(x_concat)      # (B, 1024, N)
        
        # Apply relation reasoning before pooling.
        # Spatial self-attention aggregates context over the instance.
        x_global = self.relation_module(x_global)
            
        # Pool to an instance descriptor with shape (B, 1024).
        x_global_vec = x_global.max(dim=-1, keepdim=False)[0] 
        
        # Evaluate the prediction heads.
        
        # Predict grasp parameters that use local surface information.
        x_global_repeat = x_global_vec.view(batch_size, 1024, 1).repeat(1, 1, num_points)
        
        # Fuse the local features using HTM.
        x_concat_filtered = self.htm(x_concat, x_global_repeat)
        x_final = torch.cat((x_global_repeat, x_concat_filtered), dim=1) 
        
        # Decode the outputs.
        x_score_feat = self.score_decoder(x_final)
        
        x_pos_emb = self.pos_embedding(input_points)
        x_angle_input = torch.cat((x_global_repeat, x_pos_emb, x_concat_filtered), dim=1)
        x_angle_feat = self.angle_decoder(x_angle_input)
        
        pred_score_logit = self.score_head(x_score_feat).squeeze(1) # (B, N)
        pred_angle_vec = self.angle_head(x_angle_feat)              # (B, 18, N)
        pred_width = self.width_head(x_score_feat).squeeze(1)       # (B, N)
        pred_topness_logit = self.topness_head(x_score_feat).squeeze(1)
        pred_offsets = self.offset_head(x_score_feat)
        
        return pred_score_logit, pred_angle_vec, pred_width, pred_topness_logit, pred_offsets


# ==========================================
# Multitask loss, including Topness.
# ==========================================

class MultiTaskLoss(nn.Module):
    def __init__(self, w_score=1.0, w_angle=0.5, w_width=0.5, w_topness=0.5, w_offset=1.0):
        super(MultiTaskLoss, self).__init__()
        self.weights = {
            'score': w_score,
            'angle': w_angle,
            'width': w_width,
            'topness': w_topness,
            'offset': w_offset
        }
        
        # Score Loss
        self.pos_weight_val = 3.0
        
        # Width Loss (Smooth L1)
        self.width_criterion = nn.SmoothL1Loss(reduction='none')
        
        self.topness_criterion = nn.BCEWithLogitsLoss()
        self.offset_criterion = nn.SmoothL1Loss(reduction='none')

    def forward(self, preds, targets):
        # Unpack predicted and reference values.
        pred_score_logit, pred_angle_vec, pred_width, pred_topness_logit, pred_offsets = preds
        gt_offsets, gt_score, gt_angle, gt_width, gt_topness = targets 
        
        device = gt_score.device
        
        # 1. Score Loss
        pos_weight = torch.tensor([self.pos_weight_val], device=device)
        loss_score = F.binary_cross_entropy_with_logits(
            pred_score_logit, gt_score, pos_weight=pos_weight
        )
        
        # Apply angle and width losses to positive samples.
        mask = (gt_score > 0.5).float()
        den = mask.sum() + 1e-6 
        
        # 3. Angle Loss
        PI = torch.pi
        gt_angle = torch.remainder(gt_angle, PI)
        bin_width = PI / 18.0
        gt_cls = torch.floor(gt_angle / bin_width).long()
        gt_cls = torch.clamp(gt_cls, 0, 17)
        angle_ce = F.cross_entropy(pred_angle_vec, gt_cls, reduction='none')
        vis_w = gt_topness.float()
        loss_angle = (angle_ce * mask * vis_w).sum() / ((mask * vis_w).sum() + 1e-6)
        
        # 4. Width Loss
        loss_width = (self.width_criterion(pred_width, gt_width) * mask * vis_w).sum() / ((mask * vis_w).sum() + 1e-6)
        
        if gt_topness.dim() == 1:
            gt_topness = gt_topness.unsqueeze(0).repeat(gt_score.size(0), 1)
        if gt_topness.dim() == 2 and gt_topness.size(1) == 1:
            gt_topness = gt_topness.repeat(1, pred_topness_logit.size(1))
        loss_topness = self.topness_criterion(pred_topness_logit, gt_topness.float())

        offset_loss_raw = self.offset_criterion(pred_offsets, gt_offsets).mean(dim=1)
        offset_weights = 1.0 + gt_topness.detach().float()
        loss_offset = (offset_loss_raw * offset_weights).mean()
        
        # Combine the task losses.
        total_loss = (self.weights['score'] * loss_score + 
                      self.weights['angle'] * loss_angle + 
                      self.weights['width'] * loss_width +
                      self.weights['topness'] * loss_topness +
                      self.weights['offset'] * loss_offset)
                      
        loss_dict = {
            'total': total_loss.item(),
            'score': loss_score.item(),
            'angle': loss_angle.item(),
            'width': loss_width.item(),
            'topness': loss_topness.item(),
            'offset': loss_offset.item()
        }
        
        return total_loss, loss_dict
