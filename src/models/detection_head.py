"""Detection head for rotated bounding box detection"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional


class DetectionHead(nn.Module):
    """Anchor-based rotated bounding box detection head"""
    
    def __init__(
        self,
        in_channels: int = 256,
        num_anchors: int = 9,
        num_classes: int = 1,
    ):
        """
        Args:
            in_channels: Input feature channels (from backbone)
            num_anchors: Number of anchors per spatial location
            num_classes: Number of classes (1 for vessel)
        """
        super().__init__()
        
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        
        # Classification head (confidence scores)
        self.cls_head = nn.Conv2d(
            in_channels,
            num_anchors * num_classes,
            kernel_size=3,
            stride=1,
            padding=1
        )
        
        # Regression head (bbox parameters: x, y, w, h, angle)
        self.reg_head = nn.Conv2d(
            in_channels,
            num_anchors * 5,  # 5 params: x, y, w, h, angle
            kernel_size=3,
            stride=1,
            padding=1
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        nn.init.normal_(self.cls_head.weight, std=0.01)
        nn.init.constant_(self.cls_head.bias, 0)
        
        nn.init.normal_(self.reg_head.weight, std=0.01)
        nn.init.constant_(self.reg_head.bias, 0)
    
    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            features: Backbone features (B, C, H, W)
            
        Returns:
            Tuple of:
            - Classification logits (B, num_anchors, H, W)
            - Regression deltas (B, num_anchors*5, H, W)
        """
        cls_logits = self.cls_head(features)  # (B, num_anchors*num_classes, H, W)
        reg_deltas = self.reg_head(features)  # (B, num_anchors*5, H, W)
        
        # Reshape classification
        B, _, H, W = cls_logits.shape
        cls_logits = cls_logits.view(B, self.num_anchors, self.num_classes, H, W)
        cls_logits = cls_logits.permute(0, 1, 3, 4, 2).contiguous()  # (B, num_anchors, H, W, num_classes)
        cls_logits = cls_logits.view(B, self.num_anchors, H, W)  # Single class
        
        # Reshape regression
        reg_deltas = reg_deltas.view(B, self.num_anchors, 5, H, W)
        reg_deltas = reg_deltas.permute(0, 1, 3, 4, 2).contiguous()  # (B, num_anchors, H, W, 5)
        reg_deltas = reg_deltas.view(B, self.num_anchors, H, W, 5)
        
        return cls_logits, reg_deltas
    
    def predict(
        self,
        features: torch.Tensor,
        anchors: torch.Tensor,
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.1,
        max_detections: int = 100,
    ) -> List[torch.Tensor]:
        """
        Predict detections with post-processing
        
        Args:
            features: Backbone features (B, C, H, W)
            anchors: Anchor boxes (N, 5) where N = num_anchors * H * W
            conf_threshold: Confidence threshold
            nms_threshold: NMS IoU threshold
            max_detections: Maximum number of detections per image
            
        Returns:
            List of detections per image, each as (M, 6) tensor [x, y, w, h, angle, conf]
        """
        cls_logits, reg_deltas = self.forward(features)
        
        # Apply sigmoid to get confidence scores
        conf_scores = torch.sigmoid(cls_logits)  # (B, num_anchors, H, W)
        
        B, num_anchors, H, W = cls_logits.shape
        
        # Reshape for processing
        conf_scores = conf_scores.view(B, -1)  # (B, num_anchors*H*W)
        reg_deltas = reg_deltas.view(B, -1, 5)  # (B, num_anchors*H*W, 5)
        
        all_detections = []
        
        for b in range(B):
            # Filter by confidence
            mask = conf_scores[b] > conf_threshold
            if not mask.any():
                all_detections.append(torch.empty(0, 6, device=features.device))
                continue
            
            scores = conf_scores[b][mask]
            deltas = reg_deltas[b][mask]
            anchor_subset = anchors[mask]
            
            # Decode boxes
            from src.utils.geometry import decode_boxes
            boxes = decode_boxes(anchor_subset, deltas)  # (M, 5)
            
            # Combine boxes and scores
            detections = torch.cat([boxes, scores.unsqueeze(1)], dim=1)  # (M, 6)
            
            # NMS
            detections = self._nms(detections, nms_threshold)
            
            # Limit detections
            if len(detections) > max_detections:
                detections = detections[:max_detections]
            
            all_detections.append(detections)
        
        return all_detections
    
    def _nms(self, detections: torch.Tensor, iou_threshold: float) -> torch.Tensor:
        """
        Non-maximum suppression for rotated bounding boxes
        
        Args:
            detections: (N, 6) tensor [x, y, w, h, angle, conf]
            iou_threshold: IoU threshold for NMS
            
        Returns:
            Filtered detections (M, 6)
        """
        if len(detections) == 0:
            return detections
        
        # Sort by confidence
        scores = detections[:, 5]
        sorted_indices = torch.argsort(scores, descending=True)
        detections = detections[sorted_indices]
        
        keep = []
        boxes = detections[:, :5]  # (N, 5)
        
        from src.utils.geometry import rotated_iou
        
        while len(boxes) > 0:
            # Keep first box
            keep.append(len(keep))
            if len(boxes) == 1:
                break
            
            # Compute IoU with remaining boxes
            ious = rotated_iou(boxes[0:1], boxes[1:])  # (1, N-1)
            ious = ious.squeeze(0)  # (N-1,)
            
            # Remove boxes with high IoU
            mask = ious < iou_threshold
            boxes = boxes[1:][mask]
            detections = detections[1:][mask]
        
        return detections[keep] if keep else detections[:0]

