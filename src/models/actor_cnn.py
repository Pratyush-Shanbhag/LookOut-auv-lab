"""Actor CNN for feature extraction from RoI crops"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class RotatedRoIAlign(nn.Module):
    """Rotated RoI Align for extracting feature crops around detected actors"""
    
    def __init__(
        self,
        output_size: Tuple[int, int] = (7, 7),
        spatial_scale: float = 1.0,
        sampling_ratio: int = 2,
        aligned: bool = True,
    ):
        """
        Args:
            output_size: Output size (H, W) of RoI crop
            spatial_scale: Scale factor from feature map to BEV coordinates
            sampling_ratio: Number of sampling points per bin
            aligned: Whether to use aligned RoI align
        """
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio
        self.aligned = aligned
    
    def forward(
        self,
        features: torch.Tensor,
        boxes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract rotated RoI crops from feature map
        
        Args:
            features: Feature map (B, C, H, W)
            boxes: Rotated bounding boxes (N, 5) [x, y, w, h, angle]
                  Coordinates in BEV space (not feature space)
            
        Returns:
            RoI crops (N, C, output_H, output_W)
        """
        # For now, use standard RoI align with axis-aligned boxes
        # Full rotated RoI align would require custom CUDA kernel
        # This is a simplified version that works with torchvision
        
        # Convert rotated boxes to axis-aligned boxes for RoI align
        # Get bounding box of rotated rectangle
        N = boxes.shape[0]
        device = boxes.device
        
        # Extract box parameters
        x, y, w, h, angle = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
        
        # Compute axis-aligned bounding box
        cos_a = torch.cos(angle)
        sin_a = torch.sin(angle)
        
        # Corner offsets
        corners_x = torch.stack([-w/2, w/2, w/2, -w/2], dim=1)  # (N, 4)
        corners_y = torch.stack([-h/2, -h/2, h/2, h/2], dim=1)  # (N, 4)
        
        # Rotate corners
        corners_x_rot = corners_x * cos_a.unsqueeze(1) - corners_y * sin_a.unsqueeze(1)
        corners_y_rot = corners_x * sin_a.unsqueeze(1) + corners_y * cos_a.unsqueeze(1)
        
        # Translate to center
        corners_x_rot = corners_x_rot + x.unsqueeze(1)
        corners_y_rot = corners_y_rot + y.unsqueeze(1)
        
        # Get axis-aligned bounding box
        x_min = corners_x_rot.min(dim=1)[0]
        x_max = corners_x_rot.max(dim=1)[0]
        y_min = corners_y_rot.min(dim=1)[0]
        y_max = corners_y_rot.max(dim=1)[0]
        
        # Convert to feature map coordinates
        x_min_feat = x_min * self.spatial_scale
        y_min_feat = y_min * self.spatial_scale
        x_max_feat = x_max * self.spatial_scale
        y_max_feat = y_max * self.spatial_scale
        
        # Create RoI boxes in format [batch_idx, x1, y1, x2, y2]
        batch_indices = torch.zeros(N, dtype=torch.float32, device=device)
        roi_boxes = torch.stack([
            batch_indices,
            x_min_feat,
            y_min_feat,
            x_max_feat,
            y_max_feat,
        ], dim=1)
        
        # Use torchvision RoI align
        from torchvision.ops import roi_align
        
        # Expand features if needed (handle batch dimension)
        B, C, H, W = features.shape
        if B == 1:
            # Single batch - expand roi_boxes
            roi_boxes_expanded = roi_boxes.clone()
            roi_boxes_expanded[:, 0] = 0  # All from batch 0
        else:
            # Multiple batches - need to handle per-batch
            # For simplicity, assume all boxes are from first batch
            roi_boxes_expanded = roi_boxes.clone()
            roi_boxes_expanded[:, 0] = 0
        
        # Extract RoI crops
        roi_crops = roi_align(
            features,
            [roi_boxes_expanded],
            output_size=self.output_size,
            spatial_scale=1.0,  # Already scaled
            sampling_ratio=self.sampling_ratio,
            aligned=self.aligned,
        )
        
        # Apply rotation to crops (post-processing)
        # This is a simplified approach - full rotated RoI would rotate before sampling
        # For now, we'll rely on the Actor CNN to learn rotation-invariant features
        
        return roi_crops


class ActorCNN(nn.Module):
    """Actor CNN for reducing RoI crops to feature vectors"""
    
    def __init__(
        self,
        in_channels: int = 256,
        conv_channels: list = [256, 256],  # 2 conv layers: 256→256→256
        output_dim: int = 256,
    ):
        """
        Args:
            in_channels: Input channels from backbone features (256)
            conv_channels: List of channels for each conv layer [256, 256]
            output_dim: Output feature dimension (256)
        """
        super().__init__()
        
        layers = []
        prev_channels = in_channels
        
        # Build 2 conv layers with max pooling
        for out_channels in conv_channels:
            layers.append(nn.Conv2d(prev_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            prev_channels = out_channels
        
        self.conv_layers = nn.Sequential(*layers)
        
        # Adaptive pooling to get fixed-size output
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Final projection to output dimension
        self.fc = nn.Linear(prev_channels, output_dim)
    
    def forward(self, roi_crops: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            roi_crops: RoI crops (N, C, H, W)
            
        Returns:
            Feature vectors (N, output_dim)
        """
        # Apply conv layers
        x = self.conv_layers(roi_crops)
        
        # Adaptive pooling
        x = self.adaptive_pool(x)  # (N, C, 1, 1)
        
        # Flatten
        x = x.view(x.size(0), -1)  # (N, C)
        
        # Final projection
        x = self.fc(x)  # (N, output_dim)
        
        return x


class ActorFeatureExtractor(nn.Module):
    """Complete actor feature extraction pipeline"""
    
    def __init__(
        self,
        feature_channels: int = 256,
        roi_size: Tuple[int, int] = (7, 7),
        spatial_scale: float = 0.25,  # 4x downsampling from BEV
        actor_cnn_channels: list = [256, 256],  # 2 conv layers
        local_feature_dim: int = 256,
        global_feature_dim: int = 3,
    ):
        """
        Args:
            feature_channels: Number of channels in backbone features
            roi_size: Output size of RoI crop
            spatial_scale: Scale from BEV to feature map (1/4 for 4x downsampling)
            actor_cnn_channels: Channels for Actor CNN layers
            local_feature_dim: Dimension of local features
            global_feature_dim: Dimension of global features (3: x, y, heading)
        """
        super().__init__()
        
        self.roi_align = RotatedRoIAlign(
            output_size=roi_size,
            spatial_scale=spatial_scale,
        )
        
        self.actor_cnn = ActorCNN(
            in_channels=feature_channels,
            conv_channels=actor_cnn_channels,
            output_dim=local_feature_dim,
        )
        
        self.local_feature_dim = local_feature_dim
        self.global_feature_dim = global_feature_dim
    
    def forward(
        self,
        features: torch.Tensor,
        detections: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract actor features from detections
        
        Args:
            features: Backbone features (B, C, H, W)
            detections: Detected bounding boxes (N, 5) [x, y, w, h, angle]
                       Coordinates in BEV space
            
        Returns:
            Actor features (N, local_feature_dim + global_feature_dim)
        """
        N = detections.shape[0]
        device = detections.device
        
        if N == 0:
            # No detections
            return torch.empty(0, self.local_feature_dim + self.global_feature_dim, device=device)
        
        # Extract RoI crops
        roi_crops = self.roi_align(features, detections)  # (N, C, roi_H, roi_W)
        
        # Extract local features
        local_features = self.actor_cnn(roi_crops)  # (N, local_feature_dim)
        
        # Extract global features [x, y, heading]
        global_features = detections[:, [0, 1, 4]]  # (N, 3) [x, y, angle]
        
        # Concatenate local and global features
        actor_features = torch.cat([local_features, global_features], dim=1)  # (N, local_feature_dim + 3)
        
        return actor_features
    
    def extract_from_annotations(
        self,
        features: torch.Tensor,
        annotations: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract actor features from annotations (for training)
        
        Args:
            features: Backbone features (B, C, H, W)
            annotations: Annotation boxes (N, 5) [x, y, w, h, angle]
            
        Returns:
            Actor features (N, local_feature_dim + global_feature_dim)
        """
        return self.forward(features, annotations)

