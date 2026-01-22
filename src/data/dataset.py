"""PyTorch Dataset for marine trajectory prediction"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, Optional, Tuple
from scipy.signal import savgol_filter

from .preprocessing import LidarProcessor, RadarProcessor, BEVAssembler
from .annotation_loader import AnnotationLoader
from .transforms import Compose


class MarineTrajectoryDataset(Dataset):
    """Dataset for marine vessel trajectory prediction"""
    
    def __init__(
        self,
        data_root: Path,
        annotation_path: Optional[Path] = None,
        sequence_id: str = "00",
        bev_resolution: float = 0.5,
        bev_size: Tuple[int, int] = (200, 200),
        height_threshold: float = -0.5,
        radar_intensity_scale: float = 1.0,
        prediction_horizon: float = 5.0,  # seconds
        prediction_freq: float = 2.0,  # Hz
        use_augmentation: bool = False,
        split: str = "train",  # "train", "val", or "all"
        train_val_split: float = 0.8,
    ):
        """
        Args:
            data_root: Root directory containing sequences/
            annotation_path: Path to annotation JSON file
            sequence_id: Sequence ID (e.g., "00")
            bev_resolution: Meters per pixel
            bev_size: (H, W) BEV grid size
            height_threshold: LiDAR height filter threshold
            radar_intensity_scale: Scale factor for radar intensity
            prediction_horizon: Future prediction time in seconds
            prediction_freq: Sampling frequency for future waypoints
            use_augmentation: Whether to apply data augmentation
            split: Dataset split
            train_val_split: Train/val split ratio
        """
        self.data_root = Path(data_root)
        self.sequence_id = sequence_id
        self.bev_resolution = bev_resolution
        self.bev_size = bev_size
        self.prediction_horizon = prediction_horizon
        self.prediction_freq = prediction_freq
        self.use_augmentation = use_augmentation
        
        # Processors
        self.lidar_processor = LidarProcessor(
            bev_resolution=bev_resolution,
            bev_size=bev_size,
            height_threshold=height_threshold,
        )
        self.radar_processor = RadarProcessor(
            bev_resolution=bev_resolution,
            bev_size=bev_size,
            intensity_scale=radar_intensity_scale,
        )
        self.bev_assembler = BEVAssembler(normalize=True)
        
        # Load annotations
        self.annotation_loader = None
        if annotation_path is not None and Path(annotation_path).exists():
            self.annotation_loader = AnnotationLoader(annotation_path)
        
        # Get data paths
        sequence_dir = self.data_root / "sequences" / sequence_id
        self.lidar_dir = sequence_dir / "velodyne"
        self.radar_dir = sequence_dir / "radar"
        
        # Get frame list
        lidar_files = sorted(self.lidar_dir.glob("*.bin"))
        self.frame_indices = [int(f.stem) for f in lidar_files]
        self.num_frames = len(self.frame_indices)
        
        # Split dataset
        if split in ["train", "val"]:
            split_idx = int(self.num_frames * train_val_split)
            if split == "train":
                self.frame_indices = self.frame_indices[:split_idx]
            else:
                self.frame_indices = self.frame_indices[split_idx:]
        
        # Generate ground truth trajectories
        self.gt_trajectories = self._generate_gt_trajectories()
        
        # Setup augmentation
        if use_augmentation:
            from .transforms import RandomRotation, RandomTranslation, RandomScaling
            self.transform = Compose([
                RandomRotation(max_angle=5.0, prob=0.5),
                RandomTranslation(max_translation=2.0, prob=0.5),
                RandomScaling(scale_range=(0.9, 1.1), prob=0.5),
            ])
        else:
            self.transform = None
    
    def _generate_gt_trajectories(self) -> Dict[int, np.ndarray]:
        """
        Generate ground truth trajectories from annotations
        
        Returns:
            Dict mapping frame_idx to future trajectory (T, 2)
        """
        if self.annotation_loader is None:
            return {}
        
        all_annotations = self.annotation_loader.get_all_annotations()
        if len(all_annotations) == 0:
            return {}
        
        # Extract positions over time
        positions = []
        frame_indices = []
        for frame_idx in sorted(all_annotations.keys()):
            ann = all_annotations[frame_idx]
            positions.append([ann['x'], ann['y']])
            frame_indices.append(frame_idx)
        
        positions = np.array(positions)
        
        # Apply Savitzky-Golay smoothing
        if len(positions) > 5:
            window_length = min(5, len(positions) // 2 * 2 - 1)  # Must be odd
            if window_length >= 3:
                positions[:, 0] = savgol_filter(positions[:, 0], window_length, 2)
                positions[:, 1] = savgol_filter(positions[:, 1], window_length, 2)
        
        # Generate future trajectories for each frame
        gt_trajectories = {}
        dt = 1.0 / self.prediction_freq  # Time step
        num_waypoints = int(self.prediction_horizon * self.prediction_freq)
        
        for i, frame_idx in enumerate(frame_indices):
            # Get future positions
            future_positions = []
            current_time = i
            
            for j in range(num_waypoints):
                future_time = current_time + (j + 1) * dt * 12  # Convert to frame index (12 fps)
                future_idx = int(future_time)
                
                if future_idx < len(positions):
                    # Interpolate if needed
                    if future_idx < len(positions) - 1:
                        t = future_time - future_idx
                        pos = (1 - t) * positions[future_idx] + t * positions[future_idx + 1]
                    else:
                        pos = positions[-1]
                    
                    # Convert to vessel-relative coordinates
                    current_pos = positions[i]
                    current_ann = all_annotations[frame_idx]
                    angle = current_ann['angle']
                    
                    # Relative position
                    rel_pos = pos - current_pos
                    
                    # Rotate to vessel frame
                    cos_a, sin_a = np.cos(-angle), np.sin(-angle)
                    x_rel = rel_pos[0] * cos_a - rel_pos[1] * sin_a
                    y_rel = rel_pos[0] * sin_a + rel_pos[1] * cos_a
                    
                    future_positions.append([x_rel, y_rel])
                else:
                    # Extrapolate using last velocity
                    if len(future_positions) > 0:
                        last_pos = future_positions[-1]
                        if len(future_positions) > 1:
                            vel = np.array(future_positions[-1]) - np.array(future_positions[-2])
                        else:
                            vel = np.array([0.0, 0.0])
                        future_positions.append((last_pos + vel).tolist())
                    else:
                        future_positions.append([0.0, 0.0])
            
            gt_trajectories[frame_idx] = np.array(future_positions, dtype=np.float32)
        
        return gt_trajectories
    
    def __len__(self) -> int:
        return len(self.frame_indices)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a data sample
        
        Returns:
            Dict with keys:
                - 'bev': (2, H, W) BEV tensor
                - 'annotation': Optional annotation dict
                - 'trajectory': (T, 2) future trajectory tensor
                - 'frame_idx': Frame index
        """
        frame_idx = self.frame_indices[idx]
        
        # Load LiDAR and Radar
        lidar_file = self.lidar_dir / f"{frame_idx:06d}.bin"
        radar_file = self.radar_dir / f"{frame_idx:06d}.bin"
        
        lidar_bev = self.lidar_processor.process(lidar_file)
        radar_bev = self.radar_processor.process(radar_file)
        
        # Assemble BEV
        bev = self.bev_assembler.assemble(lidar_bev, radar_bev)
        
        # Get annotation
        annotation = None
        if self.annotation_loader is not None:
            annotation = self.annotation_loader.get_annotation(frame_idx)
        
        # Apply augmentation
        if self.transform is not None and annotation is not None:
            bev, annotation = self.transform(bev, annotation)
        
        # Get ground truth trajectory
        trajectory = self.gt_trajectories.get(frame_idx, np.zeros((10, 2), dtype=np.float32))
        
        # Convert to tensors
        bev_tensor = self.bev_assembler.to_tensor(bev)
        trajectory_tensor = torch.from_numpy(trajectory)
        
        result = {
            'bev': bev_tensor,
            'trajectory': trajectory_tensor,
            'frame_idx': frame_idx,
        }
        
        # Add annotation if available
        if annotation is not None:
            result['annotation'] = annotation
            # Convert annotation to tensor format for detection head
            result['bbox'] = torch.tensor([
                annotation['x'],
                annotation['y'],
                annotation['width'],
                annotation['height'],
                annotation['angle']
            ], dtype=torch.float32)
        
        return result

