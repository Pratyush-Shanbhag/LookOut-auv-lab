#!/usr/bin/env python3
"""Evaluation script for LookOut model"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import yaml
import torch
from src.inference.predict import LookOutPredictor
from src.data import MarineTrajectoryDataset
from src.inference.visualize import plot_bev_with_trajectories, plot_trajectory_fan
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='Evaluate LookOut model')
    parser.add_argument('--config-dir', type=str, default='configs', help='Path to config directory')
    parser.add_argument('--backbone-checkpoint', type=str, required=True, help='Path to backbone checkpoint')
    parser.add_argument('--detection-checkpoint', type=str, required=True, help='Path to detection checkpoint')
    parser.add_argument('--cvae-checkpoint', type=str, required=True, help='Path to CVAE checkpoint')
    parser.add_argument('--diverse-checkpoint', type=str, required=True, help='Path to diverse sampler checkpoint')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'all'], help='Dataset split')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    parser.add_argument('--num-samples', type=int, default=None, help='Number of samples to evaluate (None for all)')
    
    args = parser.parse_args()
    
    # Load config
    config_dir = Path(args.config_dir)
    data_config = yaml.safe_load(open(config_dir / 'data.yaml'))
    model_config = yaml.safe_load(open(config_dir / 'model.yaml'))
    
    config = {
        'backbone': model_config['backbone'],
        'detection': model_config['detection'],
        'actor_cnn': model_config['actor_cnn'],
        'cvae': model_config['cvae'],
        'diverse_sampler': model_config['diverse_sampler'],
    }
    
    # Create predictor
    predictor = LookOutPredictor(
        backbone_checkpoint=Path(args.backbone_checkpoint),
        detection_checkpoint=Path(args.detection_checkpoint),
        cvae_checkpoint=Path(args.cvae_checkpoint),
        diverse_sampler_checkpoint=Path(args.diverse_checkpoint),
        device=args.device,
        config=config,
    )
    
    # Create dataset
    dataset = MarineTrajectoryDataset(
        data_root=Path(data_config['data_root']),
        annotation_path=Path(data_config.get('annotations_path', '')),
        sequence_id=data_config.get('sequence_id', '00'),
        bev_resolution=data_config['bev_resolution'],
        bev_size=tuple(data_config['bev_size']),
        split=args.split,
        use_augmentation=False,
    )
    
    print(f"Evaluating on {len(dataset)} samples...")
    
    # Evaluate
    all_metrics = []
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    num_samples = args.num_samples if args.num_samples else len(dataset)
    
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        bev = sample['bev']
        gt_trajectory = sample['trajectory'].numpy()
        
        if 'bbox' not in sample:
            continue
        
        annotation = sample['bbox']
        
        # Predict
        results = predictor.predict(bev.unsqueeze(0), annotation, deterministic=True)
        pred_trajectories = results['predictions'].numpy()  # (K, T, 2)
        
        # Compute metrics
        from src.utils.metrics import compute_all_metrics
        metrics = compute_all_metrics(
            torch.from_numpy(pred_trajectories),
            torch.from_numpy(gt_trajectory),
        )
        all_metrics.append(metrics)
        
        # Visualize
        if args.visualize and i < 10:  # Visualize first 10 samples
            # Load BEV data for visualization
            from src.data import LidarProcessor, RadarProcessor
            lidar_proc = LidarProcessor(
                bev_resolution=data_config['bev_resolution'],
                bev_size=tuple(data_config['bev_size']),
            )
            radar_proc = RadarProcessor(
                bev_resolution=data_config['bev_resolution'],
                bev_size=tuple(data_config['bev_size']),
            )
            
            sequence_dir = Path(data_config['data_root']) / 'sequences' / data_config.get('sequence_id', '00')
            frame_idx = sample['frame_idx']
            lidar_file = sequence_dir / 'velodyne' / f"{frame_idx:06d}.bin"
            radar_file = sequence_dir / 'radar' / f"{frame_idx:06d}.bin"
            
            lidar_bev = lidar_proc.process(lidar_file)
            radar_bev = radar_proc.process(radar_file)
            
            # Convert annotation to numpy
            det_np = annotation.numpy().reshape(1, -1)  # (1, 5)
            
            # Plot BEV
            plot_bev_with_trajectories(
                lidar_bev,
                radar_bev,
                detections=det_np,
                pred_trajectories=pred_trajectories,
                gt_trajectory=gt_trajectory,
                save_path=output_dir / f'sample_{i:04d}_bev.png',
                title=f"Sample {i} - Frame {frame_idx}",
                bev_resolution=data_config['bev_resolution'],
            )
            
            # Plot trajectory fan
            plot_trajectory_fan(
                pred_trajectories,
                gt_trajectory=gt_trajectory,
                save_path=output_dir / f'sample_{i:04d}_fan.png',
                title=f"Sample {i} - Trajectory Fan",
            )
    
    # Compute average metrics
    avg_metrics = {
        'minADE': np.mean([m['minADE'] for m in all_metrics]),
        'minFDE': np.mean([m['minFDE'] for m in all_metrics]),
        'meanSASD': np.mean([m['meanSASD'] for m in all_metrics]),
    }
    
    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Number of samples: {len(all_metrics)}")
    print(f"minADE: {avg_metrics['minADE']:.4f} m")
    print(f"minFDE: {avg_metrics['minFDE']:.4f} m")
    print(f"meanSASD: {avg_metrics['meanSASD']:.4f} m")
    print("=" * 60)
    
    # Save results
    results_path = output_dir / 'metrics.txt'
    with open(results_path, 'w') as f:
        f.write("Evaluation Results\n")
        f.write("=" * 60 + "\n")
        f.write(f"Number of samples: {len(all_metrics)}\n")
        f.write(f"minADE: {avg_metrics['minADE']:.4f} m\n")
        f.write(f"minFDE: {avg_metrics['minFDE']:.4f} m\n")
        f.write(f"meanSASD: {avg_metrics['meanSASD']:.4f} m\n")
    
    print(f"\nResults saved to {results_path}")
    if args.visualize:
        print(f"Visualizations saved to {output_dir}")


if __name__ == '__main__':
    main()

