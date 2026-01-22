"""Geometry utilities for rotated bounding boxes"""

import torch
import numpy as np
from typing import Tuple, Optional


def rotate_points(points: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """
    Rotate 2D points by angle
    
    Args:
        points: (N, 2) tensor of [x, y] points
        angle: (N,) tensor of rotation angles (radians)
        
    Returns:
        Rotated points (N, 2)
    """
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    
    x, y = points[:, 0], points[:, 1]
    x_rot = x * cos_a - y * sin_a
    y_rot = x * sin_a + y * cos_a
    
    return torch.stack([x_rot, y_rot], dim=1)


def box_to_corners(box: torch.Tensor) -> torch.Tensor:
    """
    Convert rotated bounding box to 4 corner points
    
    Args:
        box: (N, 5) tensor of [x, y, w, h, angle]
        
    Returns:
        Corners (N, 4, 2) tensor of corner coordinates
    """
    x, y, w, h, angle = box[:, 0], box[:, 1], box[:, 2], box[:, 3], box[:, 4]
    
    # Corner offsets in local frame
    corners_local = torch.stack([
        torch.stack([-w/2, -h/2], dim=1),
        torch.stack([w/2, -h/2], dim=1),
        torch.stack([w/2, h/2], dim=1),
        torch.stack([-w/2, h/2], dim=1),
    ], dim=1)  # (N, 4, 2)
    
    # Rotate corners
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    
    corners_rot = torch.zeros_like(corners_local)
    corners_rot[:, :, 0] = corners_local[:, :, 0] * cos_a.unsqueeze(1) - corners_local[:, :, 1] * sin_a.unsqueeze(1)
    corners_rot[:, :, 1] = corners_local[:, :, 0] * sin_a.unsqueeze(1) + corners_local[:, :, 1] * cos_a.unsqueeze(1)
    
    # Translate to center
    corners_rot[:, :, 0] += x.unsqueeze(1)
    corners_rot[:, :, 1] += y.unsqueeze(1)
    
    return corners_rot


def polygon_area(corners: torch.Tensor) -> torch.Tensor:
    """
    Compute area of polygon using shoelace formula
    
    Args:
        corners: (N, 4, 2) tensor of corner coordinates
        
    Returns:
        Areas (N,)
    """
    x = corners[:, :, 0]
    y = corners[:, :, 1]
    
    # Shoelace formula
    area = torch.abs(
        torch.sum(x * torch.roll(y, -1, dims=1), dim=1) -
        torch.sum(torch.roll(x, -1, dims=1) * y, dim=1)
    ) / 2.0
    
    return area


def rotated_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """
    Compute rotated IoU between two sets of rotated bounding boxes
    
    Args:
        box1: (N, 5) tensor of [x, y, w, h, angle]
        box2: (M, 5) tensor of [x, y, w, h, angle]
        
    Returns:
        IoU matrix (N, M)
    """
    # Convert to corners
    corners1 = box_to_corners(box1)  # (N, 4, 2)
    corners2 = box_to_corners(box2)  # (M, 4, 2)
    
    # Compute areas
    area1 = polygon_area(corners1)  # (N,)
    area2 = polygon_area(corners2)  # (M,)
    
    # For simplicity, use axis-aligned bounding box approximation
    # More accurate would require polygon intersection (complex)
    # This is a simplified version - for production, consider using
    # libraries like mmcv or rbbox_iou from rotated_iou_torch
    
    # Get axis-aligned bounding boxes
    x1_min = corners1[:, :, 0].min(dim=1)[0]  # (N,)
    x1_max = corners1[:, :, 0].max(dim=1)[0]
    y1_min = corners1[:, :, 1].min(dim=1)[0]
    y1_max = corners1[:, :, 1].max(dim=1)[0]
    
    x2_min = corners2[:, :, 0].min(dim=1)[0]  # (M,)
    x2_max = corners2[:, :, 0].max(dim=1)[0]
    y2_min = corners2[:, :, 1].min(dim=1)[0]
    y2_max = corners2[:, :, 1].max(dim=1)[0]
    
    # Compute intersection (axis-aligned approximation)
    x_min = torch.max(x1_min.unsqueeze(1), x2_min.unsqueeze(0))  # (N, M)
    x_max = torch.min(x1_max.unsqueeze(1), x2_max.unsqueeze(0))
    y_min = torch.max(y1_min.unsqueeze(1), y2_min.unsqueeze(0))
    y_max = torch.min(y1_max.unsqueeze(1), y2_max.unsqueeze(0))
    
    intersection = torch.clamp(x_max - x_min, min=0) * torch.clamp(y_max - y_min, min=0)
    
    # Union
    union = area1.unsqueeze(1) + area2.unsqueeze(0) - intersection
    
    # IoU
    iou = intersection / (union + 1e-8)
    
    return iou


def decode_boxes(
    anchors: torch.Tensor,
    deltas: torch.Tensor,
    anchor_stride: float = 0.5
) -> torch.Tensor:
    """
    Decode anchor boxes and deltas to final bounding boxes
    
    Args:
        anchors: (N, 5) anchor boxes [x, y, w, h, angle]
        deltas: (N, 5) predicted deltas [dx, dy, dw, dh, dangle]
        anchor_stride: Stride of anchor grid
        
    Returns:
        Decoded boxes (N, 5) [x, y, w, h, angle]
    """
    ax, ay, aw, ah, aangle = anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3], anchors[:, 4]
    dx, dy, dw, dh, dangle = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3], deltas[:, 4]
    
    # Decode position
    x = ax + dx * anchor_stride
    y = ay + dy * anchor_stride
    
    # Decode size (exponential for positive)
    w = aw * torch.exp(dw)
    h = ah * torch.exp(dh)
    
    # Decode angle (additive)
    angle = aangle + dangle
    
    # Normalize angle to [0, 2π]
    angle = angle % (2 * np.pi)
    
    return torch.stack([x, y, w, h, angle], dim=1)


def encode_boxes(
    boxes: torch.Tensor,
    anchors: torch.Tensor,
    anchor_stride: float = 0.5
) -> torch.Tensor:
    """
    Encode ground truth boxes relative to anchors
    
    Args:
        boxes: (N, 5) ground truth boxes [x, y, w, h, angle]
        anchors: (N, 5) anchor boxes [x, y, w, h, angle]
        anchor_stride: Stride of anchor grid
        
    Returns:
        Encoded deltas (N, 5) [dx, dy, dw, dh, dangle]
    """
    ax, ay, aw, ah, aangle = anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3], anchors[:, 4]
    gx, gy, gw, gh, gangle = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
    
    # Encode position
    dx = (gx - ax) / anchor_stride
    dy = (gy - ay) / anchor_stride
    
    # Encode size (log for positive)
    dw = torch.log(gw / (aw + 1e-8))
    dh = torch.log(gh / (ah + 1e-8))
    
    # Encode angle (difference)
    dangle = gangle - aangle
    
    # Normalize angle difference to [-π, π]
    dangle = ((dangle + np.pi) % (2 * np.pi)) - np.pi
    
    return torch.stack([dx, dy, dw, dh, dangle], dim=1)


def generate_anchors(
    bev_size: Tuple[int, int],
    bev_resolution: float,
    scales: list = [1.0, 1.5, 2.0],
    ratios: list = [0.5, 1.0, 2.0],
    angles: Optional[list] = None,
) -> torch.Tensor:
    """
    Generate anchor boxes for BEV grid
    
    Args:
        bev_size: (H, W) BEV grid size
        bev_resolution: Meters per pixel
        scales: List of anchor scales
        ratios: List of aspect ratios (w/h)
        angles: List of anchor angles (radians). If None, uses [0, π/2]
        
    Returns:
        Anchors (N, 5) [x, y, w, h, angle] in BEV coordinates
    """
    if angles is None:
        angles = [0.0, np.pi / 2]
    
    H, W = bev_size
    anchors = []
    
    # BEV grid center offset
    x_offset = -H * bev_resolution / 2
    y_offset = -W * bev_resolution / 2
    
    # Generate anchors at each grid location
    for i in range(H):
        for j in range(W):
            # Grid center in BEV coordinates
            x = x_offset + (i + 0.5) * bev_resolution
            y = y_offset + (j + 0.5) * bev_resolution
            
            # Generate anchors with different scales, ratios, and angles
            for scale in scales:
                for ratio in ratios:
                    for angle in angles:
                        # Base size (adjust based on typical vessel size)
                        base_w = 5.0  # meters
                        base_h = 2.0  # meters
                        
                        w = base_w * scale * np.sqrt(ratio)
                        h = base_h * scale / np.sqrt(ratio)
                        
                        anchors.append([x, y, w, h, angle])
    
    return torch.tensor(anchors, dtype=torch.float32)

