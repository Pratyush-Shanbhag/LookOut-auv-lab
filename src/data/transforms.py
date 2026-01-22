"""Data augmentation transforms for BEV and annotations"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional
from scipy.ndimage import rotate, shift, zoom


class BEVTransform:
    """Base class for BEV transforms"""
    
    def __call__(self, bev: np.ndarray, annotation: Optional[Dict] = None) -> Tuple[np.ndarray, Optional[Dict]]:
        """
        Apply transform to BEV and optionally annotation
        
        Args:
            bev: (2, H, W) BEV array
            annotation: Optional annotation dict
            
        Returns:
            Transformed BEV and annotation
        """
        raise NotImplementedError


class RandomRotation(BEVTransform):
    """Random rotation augmentation"""
    
    def __init__(self, max_angle: float = 5.0, prob: float = 0.5):
        """
        Args:
            max_angle: Maximum rotation angle in degrees
            prob: Probability of applying transform
        """
        self.max_angle = np.deg2rad(max_angle)
        self.prob = prob
    
    def __call__(self, bev: np.ndarray, annotation: Optional[Dict] = None) -> Tuple[np.ndarray, Optional[Dict]]:
        if np.random.rand() > self.prob:
            return bev, annotation
        
        angle = np.random.uniform(-self.max_angle, self.max_angle)
        
        # Rotate BEV
        rotated_bev = np.zeros_like(bev)
        for i in range(bev.shape[0]):
            rotated_bev[i] = rotate(bev[i], np.rad2deg(angle), reshape=False, order=1)
        
        # Rotate annotation if provided
        if annotation is not None:
            x, y = annotation['x'], annotation['y']
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            
            # Rotate position
            x_new = x * cos_a - y * sin_a
            y_new = x * sin_a + y * cos_a
            
            # Rotate angle
            angle_new = (annotation['angle'] + angle) % (2 * np.pi)
            
            annotation = annotation.copy()
            annotation['x'] = float(x_new)
            annotation['y'] = float(y_new)
            annotation['angle'] = float(angle_new)
        
        return rotated_bev, annotation


class RandomTranslation(BEVTransform):
    """Random translation augmentation"""
    
    def __init__(self, max_translation: float = 2.0, prob: float = 0.5):
        """
        Args:
            max_translation: Maximum translation in meters
            prob: Probability of applying transform
        """
        self.max_translation = max_translation
        self.prob = prob
    
    def __call__(self, bev: np.ndarray, annotation: Optional[Dict] = None) -> Tuple[np.ndarray, Optional[Dict]]:
        if np.random.rand() > self.prob:
            return bev, annotation
        
        tx = np.random.uniform(-self.max_translation, self.max_translation)
        ty = np.random.uniform(-self.max_translation, self.max_translation)
        
        # Translate BEV (using scipy for sub-pixel translation)
        translated_bev = np.zeros_like(bev)
        bev_resolution = 0.5  # TODO: Get from config
        tx_pixels = tx / bev_resolution
        ty_pixels = ty / bev_resolution
        
        for i in range(bev.shape[0]):
            translated_bev[i] = shift(bev[i], (tx_pixels, ty_pixels), order=1, mode='constant')
        
        # Translate annotation if provided
        if annotation is not None:
            annotation = annotation.copy()
            annotation['x'] = float(annotation['x'] + tx)
            annotation['y'] = float(annotation['y'] + ty)
        
        return translated_bev, annotation


class RandomScaling(BEVTransform):
    """Random scaling augmentation"""
    
    def __init__(self, scale_range: Tuple[float, float] = (0.9, 1.1), prob: float = 0.5):
        """
        Args:
            scale_range: (min_scale, max_scale)
            prob: Probability of applying transform
        """
        self.scale_range = scale_range
        self.prob = prob
    
    def __call__(self, bev: np.ndarray, annotation: Optional[Dict] = None) -> Tuple[np.ndarray, Optional[Dict]]:
        if np.random.rand() > self.prob:
            return bev, annotation
        
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        
        # Scale BEV
        scaled_bev = np.zeros_like(bev)
        for i in range(bev.shape[0]):
            scaled = zoom(bev[i], scale, order=1)
            # Crop or pad to original size
            h, w = bev.shape[1], bev.shape[2]
            sh, sw = scaled.shape
            if sh < h or sw < w:
                # Pad
                pad_h = (h - sh) // 2
                pad_w = (w - sw) // 2
                scaled = np.pad(scaled, ((pad_h, h - sh - pad_h), (pad_w, w - sw - pad_w)), mode='constant')
            else:
                # Crop
                crop_h = (sh - h) // 2
                crop_w = (sw - w) // 2
                scaled = scaled[crop_h:crop_h+h, crop_w:crop_w+w]
            scaled_bev[i] = scaled
        
        # Scale annotation if provided
        if annotation is not None:
            annotation = annotation.copy()
            annotation['x'] = float(annotation['x'] * scale)
            annotation['y'] = float(annotation['y'] * scale)
            annotation['width'] = float(annotation['width'] * scale)
            annotation['height'] = float(annotation['height'] * scale)
        
        return scaled_bev, annotation


class Compose:
    """Compose multiple transforms"""
    
    def __init__(self, transforms: list):
        self.transforms = transforms
    
    def __call__(self, bev: np.ndarray, annotation: Optional[Dict] = None) -> Tuple[np.ndarray, Optional[Dict]]:
        for transform in self.transforms:
            bev, annotation = transform(bev, annotation)
        return bev, annotation

