#!/usr/bin/env python3
"""Test script for Phase 1 data pipeline"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import (
    LidarProcessor,
    RadarProcessor,
    BEVAssembler,
    AnnotationLoader,
    MarineTrajectoryDataset,
)

def test_preprocessing():
    """Test LiDAR and Radar preprocessing"""
    print("Testing preprocessing...")
    
    data_root = Path("/home/pratyush/ISyE_Research/datasets/extracted/marine_philos")
    sequence_dir = data_root / "sequences" / "00"
    
    # Test LiDAR processing
    lidar_file = sequence_dir / "velodyne" / "000000.bin"
    if lidar_file.exists():
        lidar_proc = LidarProcessor(bev_resolution=0.5, bev_size=(200, 200))
        lidar_bev = lidar_proc.process(lidar_file)
        print(f"✓ LiDAR BEV shape: {lidar_bev.shape}, min={lidar_bev.min():.3f}, max={lidar_bev.max():.3f}")
    else:
        print(f"✗ LiDAR file not found: {lidar_file}")
    
    # Test Radar processing
    radar_file = sequence_dir / "radar" / "000000.bin"
    if radar_file.exists():
        radar_proc = RadarProcessor(bev_resolution=0.5, bev_size=(200, 200))
        radar_bev = radar_proc.process(radar_file)
        print(f"✓ Radar BEV shape: {radar_bev.shape}, min={radar_bev.min():.3f}, max={radar_bev.max():.3f}")
    else:
        print(f"✗ Radar file not found: {radar_file}")
    
    # Test BEV assembly
    if lidar_file.exists() and radar_file.exists():
        assembler = BEVAssembler()
        bev = assembler.assemble(lidar_bev, radar_bev)
        print(f"✓ Combined BEV shape: {bev.shape}, min={bev.min():.3f}, max={bev.max():.3f}")
    
    print()

def test_annotation_loader():
    """Test annotation loader"""
    print("Testing annotation loader...")
    
    annotation_path = Path(__file__).parent.parent / "data" / "annotations" / "launch_annotations.json"
    
    if annotation_path.exists():
        loader = AnnotationLoader(annotation_path, total_frames=1200, fps=12)
        all_annotations = loader.get_all_annotations()
        print(f"✓ Loaded {len(all_annotations)} annotations")
        
        # Test interpolation
        if len(all_annotations) > 0:
            frame_idx = 0
            ann = loader.get_annotation(frame_idx)
            if ann:
                print(f"✓ Sample annotation at frame {frame_idx}: x={ann['x']:.2f}, y={ann['y']:.2f}, angle={ann['angle']:.3f}")
    else:
        print(f"⚠ Annotation file not found: {annotation_path}")
        print("  (This is expected if annotations haven't been created yet)")
    
    print()

def test_dataset():
    """Test dataset"""
    print("Testing dataset...")
    
    data_root = Path("/home/pratyush/ISyE_Research/datasets/extracted/marine_philos")
    annotation_path = Path(__file__).parent.parent / "data" / "annotations" / "launch_annotations.json"
    
    try:
        dataset = MarineTrajectoryDataset(
            data_root=data_root,
            annotation_path=annotation_path if annotation_path.exists() else None,
            sequence_id="00",
            split="train",
            use_augmentation=False,
        )
        
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"✓ Sample keys: {sample.keys()}")
            print(f"  - BEV shape: {sample['bev'].shape}")
            print(f"  - Trajectory shape: {sample['trajectory'].shape}")
            print(f"  - Frame index: {sample['frame_idx']}")
            
            if 'annotation' in sample:
                print(f"  - Annotation: {sample['annotation']}")
    except Exception as e:
        print(f"✗ Error creating dataset: {e}")
        import traceback
        traceback.print_exc()
    
    print()

if __name__ == "__main__":
    print("=" * 60)
    print("Phase 1 Data Pipeline Test")
    print("=" * 60)
    print()
    
    test_preprocessing()
    test_annotation_loader()
    test_dataset()
    
    print("=" * 60)
    print("Test complete!")
    print("=" * 60)

