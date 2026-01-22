"""LiDAR and Radar preprocessing for BEV generation"""

import numpy as np
import torch
from pathlib import Path
from typing import Tuple, Optional
import struct


class LidarProcessor:
    """Process LiDAR point clouds into BEV voxel grids"""
    
    def __init__(
        self,
        bev_resolution: float = 0.5,
        bev_size: Tuple[int, int] = (200, 200),
        height_threshold: float = -0.5,
        height_channels: int = 1,
    ):
        """
        Args:
            bev_resolution: Meters per pixel
            bev_size: (height, width) of BEV grid
            height_threshold: Filter points below this z-value (water surface)
            height_channels: Number of height encoding channels
        """
        self.bev_resolution = bev_resolution
        self.bev_size = bev_size
        self.height_threshold = height_threshold
        self.height_channels = height_channels
        
        # BEV grid bounds (centered at origin)
        self.bev_range = (
            -bev_size[0] * bev_resolution / 2,
            bev_size[0] * bev_resolution / 2,
            -bev_size[1] * bev_resolution / 2,
            bev_size[1] * bev_resolution / 2,
        )  # (x_min, x_max, y_min, y_max)
    
    def load_point_cloud(self, file_path: Path) -> np.ndarray:
        """
        Load point cloud from .bin file (KITTI format: x, y, z, intensity)
        
        Args:
            file_path: Path to .bin file
            
        Returns:
            Point cloud as (N, 4) array [x, y, z, intensity]
        """
        points = np.fromfile(str(file_path), dtype=np.float32).reshape(-1, 4)
        return points
    
    def filter_water_surface(self, points: np.ndarray) -> np.ndarray:
        """Filter out points below height threshold (water surface)"""
        mask = points[:, 2] >= self.height_threshold
        return points[mask]
    
    def voxelize_to_bev(
        self,
        points: np.ndarray,
        method: str = 'max_height'
    ) -> np.ndarray:
        """
        Voxelize point cloud to BEV grid
        
        Args:
            points: (N, 4) point cloud [x, y, z, intensity]
            method: 'max_height' or 'occupancy'
            
        Returns:
            BEV grid as (H, W) array
        """
        # Filter points within BEV bounds
        x_min, x_max, y_min, y_max = self.bev_range
        mask = (
            (points[:, 0] >= x_min) & (points[:, 0] < x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] < y_max)
        )
        points = points[mask]
        
        if len(points) == 0:
            return np.zeros(self.bev_size, dtype=np.float32)
        
        # Convert to grid coordinates
        x_indices = ((points[:, 0] - x_min) / self.bev_resolution).astype(np.int32)
        y_indices = ((points[:, 1] - y_min) / self.bev_resolution).astype(np.int32)
        
        # Clamp to valid range
        x_indices = np.clip(x_indices, 0, self.bev_size[0] - 1)
        y_indices = np.clip(y_indices, 0, self.bev_size[1] - 1)
        
        # Create BEV grid
        bev_grid = np.zeros(self.bev_size, dtype=np.float32)
        
        if method == 'max_height':
            # Encode maximum height in each voxel
            for i, (x_idx, y_idx) in enumerate(zip(x_indices, y_indices)):
                height = points[i, 2]
                bev_grid[x_idx, y_idx] = max(bev_grid[x_idx, y_idx], height)
        elif method == 'occupancy':
            # Binary occupancy
            bev_grid[x_indices, y_indices] = 1.0
        else:
            raise ValueError(f"Unknown voxelization method: {method}")
        
        return bev_grid
    
    def process(self, file_path: Path) -> np.ndarray:
        """
        Complete LiDAR processing pipeline
        
        Args:
            file_path: Path to LiDAR .bin file
            
        Returns:
            BEV grid as (H, W) array
        """
        points = self.load_point_cloud(file_path)
        points = self.filter_water_surface(points)
        bev_grid = self.voxelize_to_bev(points)
        return bev_grid


class RadarProcessor:
    """Process Radar point clouds into BEV rasterization"""
    
    def __init__(
        self,
        bev_resolution: float = 0.5,
        bev_size: Tuple[int, int] = (200, 200),
        intensity_scale: float = 1.0,
    ):
        """
        Args:
            bev_resolution: Meters per pixel
            bev_size: (height, width) of BEV grid
            intensity_scale: Scale factor for radar intensity
        """
        self.bev_resolution = bev_resolution
        self.bev_size = bev_size
        self.intensity_scale = intensity_scale
        
        # BEV grid bounds (centered at origin)
        self.bev_range = (
            -bev_size[0] * bev_resolution / 2,
            bev_size[0] * bev_resolution / 2,
            -bev_size[1] * bev_resolution / 2,
            bev_size[1] * bev_resolution / 2,
        )
    
    def load_point_cloud(self, file_path: Path) -> np.ndarray:
        """
        Load radar point cloud from .bin file
        
        Args:
            file_path: Path to .bin file
            
        Returns:
            Point cloud as (N, 4) array [x, y, z, intensity] or (N, 3) [x, y, intensity]
        """
        data = np.fromfile(str(file_path), dtype=np.float32)
        
        # Try to reshape - radar might have different format
        # Common formats: (N, 3) or (N, 4)
        if len(data) % 4 == 0:
            points = data.reshape(-1, 4)
        elif len(data) % 3 == 0:
            points = data.reshape(-1, 3)
            # Add z=0 if missing
            points = np.column_stack([points, np.zeros(len(points))])
        else:
            # Try to infer from file size
            # Assume at least x, y, intensity
            n_points = len(data) // 3
            points = data[:n_points * 3].reshape(-1, 3)
            points = np.column_stack([points, np.zeros(len(points))])
        
        return points
    
    def rasterize_to_bev(self, points: np.ndarray) -> np.ndarray:
        """
        Rasterize radar points to BEV grid
        
        Args:
            points: (N, 4) radar point cloud [x, y, z, intensity]
            
        Returns:
            BEV grid as (H, W) array with intensity values
        """
        # Filter points within BEV bounds
        x_min, x_max, y_min, y_max = self.bev_range
        mask = (
            (points[:, 0] >= x_min) & (points[:, 0] < x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] < y_max)
        )
        points = points[mask]
        
        if len(points) == 0:
            return np.zeros(self.bev_size, dtype=np.float32)
        
        # Convert to grid coordinates
        x_indices = ((points[:, 0] - x_min) / self.bev_resolution).astype(np.int32)
        y_indices = ((points[:, 1] - y_min) / self.bev_resolution).astype(np.int32)
        
        # Clamp to valid range
        x_indices = np.clip(x_indices, 0, self.bev_size[0] - 1)
        y_indices = np.clip(y_indices, 0, self.bev_size[1] - 1)
        
        # Create BEV grid with intensity values
        bev_grid = np.zeros(self.bev_size, dtype=np.float32)
        
        # Use maximum intensity in each cell (or sum for multiple returns)
        intensities = points[:, 3] * self.intensity_scale
        for i, (x_idx, y_idx) in enumerate(zip(x_indices, y_indices)):
            bev_grid[x_idx, y_idx] = max(bev_grid[x_idx, y_idx], intensities[i])
        
        return bev_grid
    
    def process(self, file_path: Path) -> np.ndarray:
        """
        Complete Radar processing pipeline
        
        Args:
            file_path: Path to Radar .bin file
            
        Returns:
            BEV grid as (H, W) array
        """
        points = self.load_point_cloud(file_path)
        bev_grid = self.rasterize_to_bev(points)
        return bev_grid


class BEVAssembler:
    """Assemble LiDAR and Radar BEV grids into combined input"""
    
    def __init__(
        self,
        normalize: bool = True,
        normalize_method: str = 'per_channel'
    ):
        """
        Args:
            normalize: Whether to normalize channels
            normalize_method: 'per_channel' or 'global'
        """
        self.normalize = normalize
        self.normalize_method = normalize_method
    
    def assemble(
        self,
        lidar_bev: np.ndarray,
        radar_bev: np.ndarray
    ) -> np.ndarray:
        """
        Stack LiDAR and Radar BEV grids
        
        Args:
            lidar_bev: (H, W) LiDAR BEV grid
            radar_bev: (H, W) Radar BEV grid
            
        Returns:
            Combined BEV as (2, H, W) array [lidar, radar]
        """
        # Ensure same shape
        assert lidar_bev.shape == radar_bev.shape, \
            f"Shape mismatch: lidar {lidar_bev.shape} vs radar {radar_bev.shape}"
        
        # Stack channels
        combined = np.stack([lidar_bev, radar_bev], axis=0)
        
        # Normalize if requested
        if self.normalize:
            if self.normalize_method == 'per_channel':
                # Normalize each channel independently
                for i in range(combined.shape[0]):
                    channel = combined[i]
                    if channel.max() > channel.min():
                        combined[i] = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)
            elif self.normalize_method == 'global':
                # Normalize across all channels
                combined = (combined - combined.min()) / (combined.max() - combined.min() + 1e-8)
        
        return combined.astype(np.float32)
    
    def to_tensor(self, bev: np.ndarray) -> torch.Tensor:
        """Convert numpy array to PyTorch tensor"""
        return torch.from_numpy(bev)

