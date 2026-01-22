"""Load and interpolate manual annotations"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from collections import OrderedDict


class AnnotationLoader:
    """Load and interpolate manual annotations between keyframes"""
    
    def __init__(
        self,
        annotation_path: Path,
        total_frames: int = 1200,
        fps: int = 12,
    ):
        """
        Args:
            annotation_path: Path to JSON annotation file
            total_frames: Total number of frames in sequence
            fps: Frames per second
        """
        self.annotation_path = Path(annotation_path)
        self.total_frames = total_frames
        self.fps = fps
        self.annotations = None
        self.metadata = None
        
        if self.annotation_path.exists():
            self.load()
    
    def load(self) -> Dict:
        """Load annotations from JSON file"""
        with open(self.annotation_path, 'r') as f:
            data = json.load(f)
        
        self.metadata = data.get('metadata', {})
        self.annotations = data.get('annotations', {})
        
        # Update metadata if provided
        if 'total_frames' in self.metadata:
            self.total_frames = self.metadata['total_frames']
        if 'fps' in self.metadata:
            self.fps = self.metadata['fps']
        
        return self.annotations
    
    def get_frame_id(self, frame_idx: int) -> str:
        """Convert frame index to frame ID string"""
        return f"frame_{frame_idx:06d}"
    
    def parse_frame_id(self, frame_id: str) -> int:
        """Extract frame index from frame ID"""
        return int(frame_id.split('_')[1])
    
    def slerp_angle(self, angle1: float, angle2: float, t: float) -> float:
        """
        Spherical linear interpolation for angles
        
        Args:
            angle1: Start angle (radians)
            angle2: End angle (radians)
            t: Interpolation parameter [0, 1]
            
        Returns:
            Interpolated angle (radians)
        """
        # Normalize angles to [0, 2π]
        angle1 = angle1 % (2 * np.pi)
        angle2 = angle2 % (2 * np.pi)
        
        # Find shortest path
        diff = angle2 - angle1
        if diff > np.pi:
            diff -= 2 * np.pi
        elif diff < -np.pi:
            diff += 2 * np.pi
        
        # Interpolate
        result = angle1 + t * diff
        
        # Normalize to [0, 2π]
        return result % (2 * np.pi)
    
    def interpolate_annotation(
        self,
        frame_idx: int,
        prev_annotation: Dict,
        next_annotation: Dict,
        prev_frame_idx: int,
        next_frame_idx: int
    ) -> Dict:
        """
        Interpolate annotation for a frame between two keyframes
        
        Args:
            frame_idx: Target frame index
            prev_annotation: Previous keyframe annotation
            next_annotation: Next keyframe annotation
            prev_frame_idx: Previous keyframe index
            next_frame_idx: Next keyframe index
            
        Returns:
            Interpolated annotation dict
        """
        # Compute interpolation parameter
        if next_frame_idx == prev_frame_idx:
            t = 0.0
        else:
            t = (frame_idx - prev_frame_idx) / (next_frame_idx - prev_frame_idx)
        
        # Linear interpolation for position and dimensions
        x = prev_annotation['x'] + t * (next_annotation['x'] - prev_annotation['x'])
        y = prev_annotation['y'] + t * (next_annotation['y'] - prev_annotation['y'])
        width = prev_annotation['width'] + t * (next_annotation['width'] - prev_annotation['width'])
        height = prev_annotation['height'] + t * (next_annotation['height'] - prev_annotation['height'])
        
        # SLERP for angle
        angle = self.slerp_angle(prev_annotation['angle'], next_annotation['angle'], t)
        
        return {
            'x': float(x),
            'y': float(y),
            'width': float(width),
            'height': float(height),
            'angle': float(angle)
        }
    
    def get_all_annotations(self) -> Dict[int, Dict]:
        """
        Get annotations for all frames, interpolating between keyframes
        
        Returns:
            Dict mapping frame_idx to annotation dict
        """
        if self.annotations is None:
            return {}
        
        # Sort keyframes by frame index
        keyframes = sorted(
            [(self.parse_frame_id(k), v) for k, v in self.annotations.items()],
            key=lambda x: x[0]
        )
        
        if len(keyframes) == 0:
            return {}
        
        # Create full annotation dict
        all_annotations = {}
        
        # Handle frames before first keyframe
        first_idx, first_ann = keyframes[0]
        for frame_idx in range(first_idx):
            all_annotations[frame_idx] = first_ann.copy()
        
        # Interpolate between keyframes
        for i in range(len(keyframes) - 1):
            prev_idx, prev_ann = keyframes[i]
            next_idx, next_ann = keyframes[i + 1]
            
            # Add previous keyframe
            all_annotations[prev_idx] = prev_ann.copy()
            
            # Interpolate intermediate frames
            for frame_idx in range(prev_idx + 1, next_idx):
                interp_ann = self.interpolate_annotation(
                    frame_idx, prev_ann, next_ann, prev_idx, next_idx
                )
                all_annotations[frame_idx] = interp_ann
        
        # Add last keyframe
        last_idx, last_ann = keyframes[-1]
        all_annotations[last_idx] = last_ann.copy()
        
        # Handle frames after last keyframe
        for frame_idx in range(last_idx + 1, self.total_frames):
            all_annotations[frame_idx] = last_ann.copy()
        
        return all_annotations
    
    def get_annotation(self, frame_idx: int) -> Optional[Dict]:
        """
        Get annotation for a specific frame
        
        Args:
            frame_idx: Frame index
            
        Returns:
            Annotation dict or None if not available
        """
        all_annotations = self.get_all_annotations()
        return all_annotations.get(frame_idx)
    
    def validate_annotation(
        self,
        annotation: Dict,
        bev_size: Tuple[int, int] = (200, 200),
        bev_resolution: float = 0.5
    ) -> bool:
        """
        Validate annotation is within BEV bounds
        
        Args:
            annotation: Annotation dict
            bev_size: (H, W) BEV grid size
            bev_resolution: Meters per pixel
            
        Returns:
            True if valid, False otherwise
        """
        x, y = annotation['x'], annotation['y']
        w, h = annotation['width'], annotation['height']
        
        # BEV bounds (centered at origin)
        x_min = -bev_size[0] * bev_resolution / 2
        x_max = bev_size[0] * bev_resolution / 2
        y_min = -bev_size[1] * bev_resolution / 2
        y_max = bev_size[1] * bev_resolution / 2
        
        # Check if center is within bounds
        if not (x_min <= x < x_max and y_min <= y < y_max):
            return False
        
        # Check if bounding box extends beyond bounds (with some margin)
        margin = max(w, h) / 2
        if (x - margin < x_min or x + margin >= x_max or
            y - margin < y_min or y + margin >= y_max):
            return False
        
        return True
    
    def get_valid_annotations(
        self,
        bev_size: Tuple[int, int] = (200, 200),
        bev_resolution: float = 0.5
    ) -> Dict[int, Dict]:
        """Get all valid annotations (within BEV bounds)"""
        all_annotations = self.get_all_annotations()
        valid = {}
        
        for frame_idx, ann in all_annotations.items():
            if self.validate_annotation(ann, bev_size, bev_resolution):
                valid[frame_idx] = ann
        
        return valid

