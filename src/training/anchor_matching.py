"""Anchor matching for detection training"""

import torch
import numpy as np
from typing import Tuple, Optional
from src.utils.geometry import rotated_iou, encode_boxes, generate_anchors


def match_anchors(
    anchors: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_threshold: float = 0.5,
    iou_neg_threshold: float = 0.3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Match anchors to ground truth boxes
    
    Args:
        anchors: (N, 5) anchor boxes [x, y, w, h, angle]
        gt_boxes: (M, 5) ground truth boxes [x, y, w, h, angle]
        iou_threshold: IoU threshold for positive anchors
        iou_neg_threshold: IoU threshold for negative anchors
        
    Returns:
        Tuple of:
        - cls_targets: (N,) classification targets (0 or 1)
        - reg_targets: (N, 5) regression targets (deltas)
        - pos_mask: (N,) boolean mask for positive anchors
    """
    N = len(anchors)
    M = len(gt_boxes)
    
    if M == 0:
        # No ground truth boxes
        cls_targets = torch.zeros(N, dtype=torch.float32, device=anchors.device)
        reg_targets = torch.zeros(N, 5, dtype=torch.float32, device=anchors.device)
        pos_mask = torch.zeros(N, dtype=torch.bool, device=anchors.device)
        return cls_targets, reg_targets, pos_mask
    
    # Compute IoU matrix
    iou_matrix = rotated_iou(anchors, gt_boxes)  # (N, M)
    
    # Find best match for each anchor
    best_iou, best_gt_idx = iou_matrix.max(dim=1)  # (N,)
    
    # Positive anchors: IoU > threshold
    pos_mask = best_iou >= iou_threshold
    
    # Negative anchors: IoU < neg_threshold
    neg_mask = best_iou < iou_neg_threshold
    
    # Classification targets
    cls_targets = torch.zeros(N, dtype=torch.float32, device=anchors.device)
    cls_targets[pos_mask] = 1.0
    
    # Regression targets (only for positive anchors)
    reg_targets = torch.zeros(N, 5, dtype=torch.float32, device=anchors.device)
    
    if pos_mask.any():
        pos_anchors = anchors[pos_mask]
        pos_gt_boxes = gt_boxes[best_gt_idx[pos_mask]]
        pos_deltas = encode_boxes(pos_gt_boxes, pos_anchors)
        reg_targets[pos_mask] = pos_deltas
    
    return cls_targets, reg_targets, pos_mask


def create_anchor_targets(
    anchors: torch.Tensor,
    gt_boxes: torch.Tensor,
    feature_size: Tuple[int, int],
    num_anchors: int = 9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create anchor targets for detection head
    
    Args:
        anchors: (N, 5) anchor boxes where N = num_anchors * H * W
        gt_boxes: (M, 5) ground truth boxes
        feature_size: (H, W) feature map size
        num_anchors: Number of anchors per spatial location
        
    Returns:
        Tuple of:
        - cls_targets: (num_anchors, H, W) classification targets
        - reg_targets: (num_anchors, H, W, 5) regression targets
        - pos_mask: (num_anchors, H, W) positive anchor mask
    """
    H, W = feature_size
    
    # Match anchors
    cls_targets_flat, reg_targets_flat, pos_mask_flat = match_anchors(anchors, gt_boxes)
    
    # Reshape to (num_anchors, H, W)
    cls_targets = cls_targets_flat.view(num_anchors, H, W)
    pos_mask = pos_mask_flat.view(num_anchors, H, W)
    
    # Reshape regression to (num_anchors, H, W, 5)
    reg_targets = reg_targets_flat.view(num_anchors, H, W, 5)
    
    return cls_targets, reg_targets, pos_mask

