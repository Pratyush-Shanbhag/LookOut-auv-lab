"""CNN Backbone for LiDAR + Radar BEV processing"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class ResidualBlock(nn.Module):
    """Residual block with GroupNorm"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        num_layers: int = 2,
        use_groupnorm: bool = True,
        num_groups: int = 32,
    ):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            stride: Stride for first conv layer
            num_layers: Number of conv layers in block
            use_groupnorm: Whether to use GroupNorm
            num_groups: Number of groups for GroupNorm
        """
        super().__init__()
        
        layers = []
        
        # First layer (may have stride)
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        if use_groupnorm:
            layers.append(nn.GroupNorm(num_groups, out_channels))
        else:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # Remaining layers
        for _ in range(num_layers - 1):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            if use_groupnorm:
                layers.append(nn.GroupNorm(num_groups, out_channels))
            else:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        
        self.conv_layers = nn.Sequential(*layers)
        
        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups, out_channels) if use_groupnorm else nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        out = self.conv_layers(x)
        out = out + self.shortcut(x)
        out = F.relu(out, inplace=True)
        return out


class MultiResolutionBackbone(nn.Module):
    """Backbone with multi-resolution feature concatenation (inspired by PIXOR)"""
    
    def __init__(
        self,
        in_channels: int,
        channels: List[int],
        strides: List[int],
        layers_per_block: List[int],
        use_groupnorm: bool = True,
        num_groups: int = 32,
    ):
        """
        Args:
            in_channels: Input channels
            channels: List of output channels for each block
            strides: List of strides for each block
            layers_per_block: List of number of layers per block
            use_groupnorm: Whether to use GroupNorm
            num_groups: Number of groups for GroupNorm
        """
        super().__init__()
        
        assert len(channels) == len(strides) == len(layers_per_block), \
            "channels, strides, and layers_per_block must have same length"
        
        self.blocks = nn.ModuleList()
        self.channels = channels
        self.strides = strides
        
        # Build residual blocks
        prev_channels = in_channels
        for out_channels, stride, num_layers in zip(channels, strides, layers_per_block):
            block = ResidualBlock(
                in_channels=prev_channels,
                out_channels=out_channels,
                stride=stride,
                num_layers=num_layers,
                use_groupnorm=use_groupnorm,
                num_groups=num_groups,
            )
            self.blocks.append(block)
            prev_channels = out_channels
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass with multi-resolution feature extraction
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Tuple of:
            - Final feature map
            - List of multi-resolution features (for concatenation)
        """
        features = []
        
        for block in self.blocks:
            x = block(x)
            features.append(x)
        
        # Concatenate multi-resolution features (upsample smaller ones to match largest)
        # Following PIXOR: upsample all to match the resolution of the last feature map
        final_size = features[-1].shape[2:]  # (H, W) of last feature map
        
        upsampled_features = []
        for feat in features:
            if feat.shape[2:] != final_size:
                feat = F.interpolate(feat, size=final_size, mode='bilinear', align_corners=False)
            upsampled_features.append(feat)
        
        # Concatenate along channel dimension
        multi_res_feat = torch.cat(upsampled_features, dim=1)
        
        return multi_res_feat, features


class LidarBranch(nn.Module):
    """LiDAR branch of the backbone"""
    
    def __init__(
        self,
        in_channels: int = 1,
        channels: List[int] = [32, 64, 128, 256],
        strides: List[int] = [1, 2, 2, 2],
        layers_per_block: List[int] = [2, 2, 3, 6],
        use_groupnorm: bool = True,
        num_groups: int = 32,
    ):
        """
        Args:
            in_channels: Input channels (1 for LiDAR BEV)
            channels: Output channels for each block
            strides: Strides for each block
            layers_per_block: Number of layers per block
            use_groupnorm: Whether to use GroupNorm
            num_groups: Number of groups for GroupNorm
        """
        super().__init__()
        self.backbone = MultiResolutionBackbone(
            in_channels=in_channels,
            channels=channels,
            strides=strides,
            layers_per_block=layers_per_block,
            use_groupnorm=use_groupnorm,
            num_groups=num_groups,
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass
        
        Args:
            x: LiDAR BEV (B, 1, H, W)
            
        Returns:
            Tuple of (multi-resolution features, list of block outputs)
        """
        return self.backbone(x)


class RadarBranch(nn.Module):
    """Radar branch of the backbone (replaces HD Map branch)"""
    
    def __init__(
        self,
        in_channels: int = 1,
        channels: List[int] = [16, 32, 64, 128],
        strides: List[int] = [1, 2, 2, 2],
        layers_per_block: List[int] = [2, 2, 3, 3],
        use_groupnorm: bool = True,
        num_groups: int = 32,
    ):
        """
        Args:
            in_channels: Input channels (1 for Radar BEV)
            channels: Output channels for each block
            strides: Strides for each block
            layers_per_block: Number of layers per block
            use_groupnorm: Whether to use GroupNorm
            num_groups: Number of groups for GroupNorm
        """
        super().__init__()
        self.backbone = MultiResolutionBackbone(
            in_channels=in_channels,
            channels=channels,
            strides=strides,
            layers_per_block=layers_per_block,
            use_groupnorm=use_groupnorm,
            num_groups=num_groups,
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass
        
        Args:
            x: Radar BEV (B, 1, H, W)
            
        Returns:
            Tuple of (multi-resolution features, list of block outputs)
        """
        return self.backbone(x)


class FusionHeader(nn.Module):
    """Fusion header to combine LiDAR and Radar features"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 256,
        num_layers: int = 4,
        use_groupnorm: bool = True,
        num_groups: int = 32,
    ):
        """
        Args:
            in_channels: Input channels (sum of LiDAR + Radar multi-res features)
            out_channels: Output channels (256)
            num_layers: Number of conv layers (4)
            use_groupnorm: Whether to use GroupNorm
            num_groups: Number of groups for GroupNorm
        """
        super().__init__()
        
        layers = []
        prev_channels = in_channels
        
        for i in range(num_layers):
            layers.append(nn.Conv2d(prev_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            if use_groupnorm:
                layers.append(nn.GroupNorm(num_groups, out_channels))
            else:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            prev_channels = out_channels
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Concatenated LiDAR + Radar features (B, C, H, W)
            
        Returns:
            Fused feature map (B, 256, H, W)
        """
        return self.layers(x)


class LookOutBackbone(nn.Module):
    """Full LookOut backbone combining LiDAR and Radar branches"""
    
    def __init__(
        self,
        lidar_channels: List[int] = [32, 64, 128, 256],
        lidar_strides: List[int] = [1, 2, 2, 2],
        lidar_layers: List[int] = [2, 2, 3, 6],
        radar_channels: List[int] = [16, 32, 64, 128],
        radar_strides: List[int] = [1, 2, 2, 2],
        radar_layers: List[int] = [2, 2, 3, 3],
        fusion_channels: int = 256,
        fusion_layers: int = 4,
        use_groupnorm: bool = True,
        num_groups: int = 32,
    ):
        """
        Args:
            lidar_channels: Output channels for LiDAR blocks
            lidar_strides: Strides for LiDAR blocks
            lidar_layers: Number of layers per LiDAR block
            radar_channels: Output channels for Radar blocks
            radar_strides: Strides for Radar blocks
            radar_layers: Number of layers per Radar block
            fusion_channels: Output channels for fusion header (256)
            fusion_layers: Number of layers in fusion header (4)
            use_groupnorm: Whether to use GroupNorm
            num_groups: Number of groups for GroupNorm
        """
        super().__init__()
        
        # LiDAR branch
        self.lidar_branch = LidarBranch(
            in_channels=1,
            channels=lidar_channels,
            strides=lidar_strides,
            layers_per_block=lidar_layers,
            use_groupnorm=use_groupnorm,
            num_groups=num_groups,
        )
        
        # Radar branch
        self.radar_branch = RadarBranch(
            in_channels=1,
            channels=radar_channels,
            strides=radar_strides,
            layers_per_block=radar_layers,
            use_groupnorm=use_groupnorm,
            num_groups=num_groups,
        )
        
        # Compute input channels for fusion header
        # Sum of multi-resolution features from both branches
        lidar_multi_res_channels = sum(lidar_channels)
        radar_multi_res_channels = sum(radar_channels)
        fusion_in_channels = lidar_multi_res_channels + radar_multi_res_channels
        
        # Fusion header
        self.fusion_header = FusionHeader(
            in_channels=fusion_in_channels,
            out_channels=fusion_channels,
            num_layers=fusion_layers,
            use_groupnorm=use_groupnorm,
            num_groups=num_groups,
        )
    
    def forward(self, bev: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            bev: Combined BEV input (B, 2, H, W) where channel 0=LiDAR, channel 1=Radar
            
        Returns:
            Feature map (B, 256, H/4, W/4) - 4x downsampled
        """
        # Split into LiDAR and Radar
        lidar_bev = bev[:, 0:1, :, :]  # (B, 1, H, W)
        radar_bev = bev[:, 1:2, :, :]  # (B, 1, H, W)
        
        # Process through branches
        lidar_feat, _ = self.lidar_branch(lidar_bev)  # Multi-resolution features
        radar_feat, _ = self.radar_branch(radar_bev)  # Multi-resolution features
        
        # Concatenate features
        combined_feat = torch.cat([lidar_feat, radar_feat], dim=1)
        
        # Fuse through header
        fused_feat = self.fusion_header(combined_feat)
        
        return fused_feat

