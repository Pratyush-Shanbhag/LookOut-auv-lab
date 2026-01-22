#!/usr/bin/env python3
"""Test script for Phase 4 actor feature extraction"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.models import LookOutBackbone, DetectionHead, ActorFeatureExtractor

def test_actor_feature_extraction():
    """Test actor feature extraction pipeline"""
    print("Testing Actor Feature Extraction...")
    print("=" * 60)
    
    # Create models
    backbone = LookOutBackbone()
    detection_head = DetectionHead(in_channels=256, num_anchors=9, num_classes=1)
    feature_extractor = ActorFeatureExtractor(
        feature_channels=256,
        roi_size=(7, 7),
        spatial_scale=0.25,  # 4x downsampling
        actor_cnn_channels=[256, 256],  # 2 conv layers
        local_feature_dim=256,
        global_feature_dim=3,
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in feature_extractor.parameters())
    print(f"Actor Feature Extractor parameters: {total_params:,}")
    print()
    
    # Test forward pass
    batch_size = 2
    bev_size = (200, 200)
    
    # Create dummy input
    dummy_bev = torch.randn(batch_size, 2, bev_size[0], bev_size[1])
    print(f"Input BEV shape: {dummy_bev.shape}")
    
    # Forward through backbone
    features = backbone(dummy_bev)  # (B, 256, H/4, W/4)
    print(f"Backbone features shape: {features.shape}")
    
    # Simulate detections (in BEV coordinates)
    # Format: [x, y, w, h, angle]
    detections = torch.tensor([
        [50.0, 30.0, 5.0, 2.0, 0.785],  # Detection 1
        [60.0, 40.0, 6.0, 2.5, 1.047],  # Detection 2
    ], dtype=torch.float32)
    
    print(f"Detections shape: {detections.shape}")
    print(f"Detections: {detections}")
    print()
    
    # Extract actor features
    # For batch processing, we need to handle each image separately
    # In practice, detections would come from detection head per image
    
    # Test with single image
    single_features = features[0:1]  # (1, 256, 50, 50)
    actor_features = feature_extractor(single_features, detections)
    
    print(f"Actor features shape: {actor_features.shape}")
    print(f"Expected: ({len(detections)}, 259) = (local:256 + global:3)")
    print()
    
    # Verify dimensions
    assert actor_features.shape == (len(detections), 259), \
        f"Shape mismatch: got {actor_features.shape}, expected ({len(detections)}, 259)"
    
    print("✓ Actor feature extraction successful!")
    print()
    
    # Test individual components
    print("Testing individual components...")
    
    # Test RoI Align
    roi_crops = feature_extractor.roi_align(single_features, detections)
    print(f"RoI crops shape: {roi_crops.shape}")
    print(f"Expected: ({len(detections)}, 256, 7, 7)")
    assert roi_crops.shape == (len(detections), 256, 7, 7), \
        f"RoI crops shape mismatch: {roi_crops.shape}"
    
    # Test Actor CNN
    local_features = feature_extractor.actor_cnn(roi_crops)
    print(f"Local features shape: {local_features.shape}")
    print(f"Expected: ({len(detections)}, 256)")
    assert local_features.shape == (len(detections), 256), \
        f"Local features shape mismatch: {local_features.shape}"
    
    # Test global features
    global_features = detections[:, [0, 1, 4]]  # [x, y, angle]
    print(f"Global features shape: {global_features.shape}")
    print(f"Expected: ({len(detections)}, 3)")
    assert global_features.shape == (len(detections), 3), \
        f"Global features shape mismatch: {global_features.shape}"
    
    print()
    print("✓ All components working correctly!")
    print()
    
    # Test with no detections
    print("Testing with no detections...")
    empty_detections = torch.empty(0, 5, dtype=torch.float32)
    empty_features = feature_extractor(single_features, empty_detections)
    print(f"Empty features shape: {empty_features.shape}")
    assert empty_features.shape == (0, 259), \
        f"Empty features shape mismatch: {empty_features.shape}"
    print("✓ Handles empty detections correctly!")
    print()
    
    print("=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)

if __name__ == "__main__":
    test_actor_feature_extraction()

