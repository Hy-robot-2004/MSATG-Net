import logging
import os
import torch
import numpy as np
from sklearn.cluster import MeanShift
from scipy.optimize import linear_sum_assignment

def get_logger(log_dir):
    logger = logging.getLogger(log_dir)
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    file_handler = logging.FileHandler(os.path.join(log_dir, 'train.log'))
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger

def save_checkpoint(state, filename='checkpoint.pth'):
    torch.save(state, filename)

def compute_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 0.0
    return intersection / union

def evaluate_one_scan(pred_offsets, points, gt_labels, bandwidth=0.23):
    """
    Evaluate one scan using MeanShift clustering.
    pred_offsets: (3, N)
    points: (3, N) - original xyz (or scaled)
    gt_labels: (N,)
    """
    # 1. Shift points
    shifted_points = points + pred_offsets
    shifted_points = shifted_points.T # (N, 3)
    
    # 2. MeanShift Clustering
    try:
        ms = MeanShift(bandwidth=bandwidth, bin_seeding=True, n_jobs=1)
        pred_labels = ms.fit_predict(shifted_points)
    except Exception as e:
        # Fallback if clustering fails
        print(f"Clustering failed: {e}")
        pred_labels = np.zeros(points.shape[1])
        
    unique_pred = np.unique(pred_labels)
    unique_gt = np.unique(gt_labels)
    
    # Ignore background if present (usually label 0 is background in some datasets, 
    # but here we treat all as instances or check requirements. 
    # User didn't specify background handling, assuming all points matter or 0 is ignored?
    # In preprocess, 0 is ground/background.
    
    # Filter out background (label 0) from evaluation
    # valid_mask = (gt_labels != 0)
    # But for instance segmentation of sandbags, maybe we only care about sandbags (label > 0).
    # Let's assume label 0 is background and ignore it for metric calculation.
    
    gt_instances = unique_gt[unique_gt != 0]
    pred_instances = unique_pred # Predictions might not have specific 0, just cluster IDs
    
    if len(gt_instances) == 0:
        return 0.0, 0.0 # No instances to detect
        
    # Match predictions to GT
    # Cost matrix for Hungarian algorithm (Maximize IoU -> Minimize 1-IoU)
    cost_matrix = np.zeros((len(gt_instances), len(pred_instances)))
    
    for i, gt_id in enumerate(gt_instances):
        gt_mask = (gt_labels == gt_id)
        for j, pred_id in enumerate(pred_instances):
            pred_mask = (pred_labels == pred_id)
            iou = compute_iou(pred_mask, gt_mask)
            cost_matrix[i, j] = 1.0 - iou
            
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    ious = []
    for r, c in zip(row_ind, col_ind):
        iou = 1.0 - cost_matrix[r, c]
        ious.append(iou)
        
    # mIoU: Average IoU of matched instances
    # Note: Unmatched GT instances count as 0 IoU? Standard mIoU usually averages over all classes/instances.
    # Here we can calculate mean IoU of matched pairs, or penalize missed ones.
    # Standard Instance Segmentation mIoU: Average IoU over all GT instances (missed = 0)
    
    total_iou = sum(ious)
    miou = total_iou / len(gt_instances)
    
    # mAP: Usually calculated at different IoU thresholds (0.5, 0.75, etc.)
    # Here we simplify to AP@0.5
    tp = 0
    for iou in ious:
        if iou >= 0.5:
            tp += 1
            
    # Precision = TP / (TP + FP) -> Total Predicted Instances
    # Recall = TP / (TP + FN) -> Total GT Instances
    # AP usually requires PR curve. For simplicity in this context (often used in Point Cloud papers),
    # we might report Precision@0.5 and Recall@0.5 or just the ratio of TP to GT.
    # Let's return mean IoU and AP@0.5 (TP / len(gt_instances))
    
    ap_50 = tp / len(gt_instances)
    
    return miou, ap_50