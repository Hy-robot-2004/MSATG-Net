import torch
import torch.nn as nn
import torch.nn.functional as F

class CenterOffsetLoss(nn.Module):
    """Instance-centre displacement loss with Smooth L1 regression and a cosine direction term."""
    def __init__(self, lambda_val=1.0):
        super(CenterOffsetLoss, self).__init__()
        self.lambda_val = lambda_val  # Balance the two terms with lambda, set to 1.0 in the paper.

    def forward(self, pred_offsets, gt_offsets, mask=None):
        """Compute displacement loss from predicted and reference offsets of shape (B, 3, N). The optional mask of shape (B, N) selects foreground points. Return the total, regression and direction losses."""
        
        # Reorder the tensors from (B, 3, N) to (B, N, 3).
        pred_offsets = pred_offsets.transpose(1, 2).contiguous()
        gt_offsets = gt_offsets.transpose(1, 2).contiguous()
        
        # Apply the foreground mask when provided.
        if mask is not None:
            # Flatten the mask to a Boolean index.
            valid_mask = mask.view(-1) > 0
            
            # Flatten both tensors and retain valid points.
            pred_valid = pred_offsets.view(-1, 3)[valid_mask]
            gt_valid = gt_offsets.view(-1, 3)[valid_mask]
        else:
            # Use every point when no mask is provided.
            pred_valid = pred_offsets.view(-1, 3)
            gt_valid = gt_offsets.view(-1, 3)

        # Return a differentiable zero when the batch has no valid points.
        if pred_valid.shape[0] == 0:
            return torch.tensor(0.0, device=pred_offsets.device, requires_grad=True), 0.0, 0.0

        # -----------------------------------------------------------------
        # Smooth L1 regression.
        # Use component-wise Smooth L1 on the selected offsets.
        # -----------------------------------------------------------------
        l_reg = F.smooth_l1_loss(pred_valid, gt_valid, reduction='mean')

        # -----------------------------------------------------------------
        # Direction consistency.
        # Measure the alignment of predicted and reference vectors.
        # -----------------------------------------------------------------
        # Compute the normalised dot product.
        # Use eps=1e-8 to guard against zero norms.
        cosine_sim = F.cosine_similarity(pred_valid, gt_valid, dim=1, eps=1e-8)
        
        # Minimise one minus cosine similarity to align the vectors.
        l_dir = torch.mean(1.0 - cosine_sim)

        # -----------------------------------------------------------------
        # Combine the loss terms.
        # Apply the direction weight to the cosine term.
        # -----------------------------------------------------------------
        total_loss = l_reg + self.lambda_val * l_dir
        
        return total_loss, l_reg, l_dir

# ------------------------------------------------------
# Compatibility alias.
# Keep the InstanceSegLoss name available for existing callers.
# ------------------------------------------------------
class InstanceSegLoss(nn.Module):
    def __init__(self):
        super(InstanceSegLoss, self).__init__()
        self.criterion = CenterOffsetLoss(lambda_val=1.0)
    
    def forward(self, pred, target, mask=None):
        return self.criterion(pred, target, mask)
