#!/usr/bin/env python3
"""Test script for Phase 2 backbone architecture"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.models import LookOutBackbone

def test_backbone():
    """Test the full backbone architecture"""
    print("Testing LookOut Backbone...")
    print("=" * 60)
    
    # Create model
    backbone = LookOutBackbone(
        lidar_channels=[32, 64, 128, 256],
        lidar_strides=[1, 2, 2, 2],
        lidar_layers=[2, 2, 3, 6],
        radar_channels=[16, 32, 64, 128],
        radar_strides=[1, 2, 2, 2],
        radar_layers=[2, 2, 3, 3],
        fusion_channels=256,
        fusion_layers=4,
        use_groupnorm=True,
        num_groups=32,
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in backbone.parameters())
    trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()
    
    # Test forward pass
    batch_size = 2
    bev_size = (200, 200)  # (H, W)
    
    # Create dummy input: (B, 2, H, W) where channel 0=LiDAR, channel 1=Radar
    dummy_bev = torch.randn(batch_size, 2, bev_size[0], bev_size[1])
    
    print(f"Input shape: {dummy_bev.shape}")
    
    # Forward pass
    backbone.eval()
    with torch.no_grad():
        output = backbone(dummy_bev)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected: ({batch_size}, 256, {bev_size[0]//4}, {bev_size[1]//4})")
    print()
    
    # Verify output shape
    expected_shape = (batch_size, 256, bev_size[0] // 4, bev_size[1] // 4)
    assert output.shape == expected_shape, \
        f"Shape mismatch: got {output.shape}, expected {expected_shape}"
    
    print("✓ Backbone forward pass successful!")
    print()
    
    # Test individual branches
    print("Testing individual branches...")
    
    lidar_input = dummy_bev[:, 0:1, :, :]
    radar_input = dummy_bev[:, 1:2, :, :]
    
    with torch.no_grad():
        lidar_feat, lidar_features = backbone.lidar_branch(lidar_input)
        radar_feat, radar_features = backbone.radar_branch(radar_input)
    
    print(f"LiDAR multi-res features shape: {lidar_feat.shape}")
    print(f"Radar multi-res features shape: {radar_feat.shape}")
    print(f"Number of LiDAR block outputs: {len(lidar_features)}")
    print(f"Number of Radar block outputs: {len(radar_features)}")
    print()
    
    # Verify multi-resolution concatenation
    lidar_expected_channels = sum([32, 64, 128, 256])  # 480
    radar_expected_channels = sum([16, 32, 64, 128])  # 240
    
    assert lidar_feat.shape[1] == lidar_expected_channels, \
        f"LiDAR channels mismatch: got {lidar_feat.shape[1]}, expected {lidar_expected_channels}"
    assert radar_feat.shape[1] == radar_expected_channels, \
        f"Radar channels mismatch: got {radar_feat.shape[1]}, expected {radar_expected_channels}"
    
    print("✓ Multi-resolution feature concatenation verified!")
    print()
    
    # Test with different input sizes
    print("Testing with different input sizes...")
    test_sizes = [(100, 100), (400, 400)]
    
    for h, w in test_sizes:
        test_input = torch.randn(1, 2, h, w)
        with torch.no_grad():
            test_output = backbone(test_input)
        expected_h, expected_w = h // 4, w // 4
        assert test_output.shape == (1, 256, expected_h, expected_w), \
            f"Size test failed for ({h}, {w}): got {test_output.shape}"
        print(f"  ✓ Input ({h}, {w}) -> Output ({expected_h}, {expected_w})")
    
    print()
    print("=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)

if __name__ == "__main__":
    test_backbone()

