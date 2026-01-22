"""Inference pipeline for generating predictions"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.models import (
    LookOutBackbone,
    DetectionHead,
    ActorFeatureExtractor,
    CVAEDecoder,
    DiverseSampler,
)
from src.data import MarineTrajectoryDataset
from src.utils.metrics import compute_all_metrics


class LookOutPredictor:
    """Complete inference pipeline for LookOut"""
    
    def __init__(
        self,
        backbone_checkpoint: Path,
        detection_checkpoint: Path,
        cvae_checkpoint: Path,
        diverse_sampler_checkpoint: Path,
        device: str = "cuda",
        config: Optional[Dict] = None,
    ):
        """
        Args:
            backbone_checkpoint: Path to backbone checkpoint
            detection_checkpoint: Path to detection checkpoint
            cvae_checkpoint: Path to CVAE checkpoint
            diverse_sampler_checkpoint: Path to diverse sampler checkpoint
            device: Device to use
            config: Optional config dict
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Load models
        self._load_models(
            backbone_checkpoint,
            detection_checkpoint,
            cvae_checkpoint,
            diverse_sampler_checkpoint,
            config,
        )
    
    def _load_models(
        self,
        backbone_checkpoint: Path,
        detection_checkpoint: Path,
        cvae_checkpoint: Path,
        diverse_sampler_checkpoint: Path,
        config: Optional[Dict],
    ):
        """Load all model components"""
        # Default config values
        if config is None:
            config = {
                'backbone': {'fusion_channels': 256},
                'detection': {'num_anchors': 9, 'num_classes': 1},
                'actor_cnn': {'roi_size': [7, 7], 'output_dim': 256, 'global_feature_dim': 3},
                'cvae': {'latent_dim': 32, 'decoder_hidden_dim': 256, 'decoder_layers': 4},
                'diverse_sampler': {'k_samples': 3, 'latent_dim': 32},
            }
        
        # Backbone
        self.backbone = LookOutBackbone().to(self.device)
        backbone_state = torch.load(backbone_checkpoint, map_location=self.device)
        if 'backbone_state_dict' in backbone_state:
            self.backbone.load_state_dict(backbone_state['backbone_state_dict'])
        else:
            self.backbone.load_state_dict(backbone_state)
        self.backbone.eval()
        
        # Detection head
        self.detection_head = DetectionHead(
            in_channels=config['backbone']['fusion_channels'],
            num_anchors=config['detection']['num_anchors'],
            num_classes=config['detection']['num_classes'],
        ).to(self.device)
        detection_state = torch.load(detection_checkpoint, map_location=self.device)
        if 'detection_head_state_dict' in detection_state:
            self.detection_head.load_state_dict(detection_state['detection_head_state_dict'])
        else:
            self.detection_head.load_state_dict(detection_state)
        self.detection_head.eval()
        
        # Actor feature extractor
        self.feature_extractor = ActorFeatureExtractor(
            feature_channels=config['backbone']['fusion_channels'],
            roi_size=tuple(config['actor_cnn']['roi_size']),
            spatial_scale=0.25,
            actor_cnn_channels=[256, 256],
            local_feature_dim=config['actor_cnn']['output_dim'],
            global_feature_dim=config['actor_cnn']['global_feature_dim'],
        ).to(self.device)
        self.feature_extractor.eval()
        
        # CVAE Decoder
        self.decoder = CVAEDecoder(
            actor_feature_dim=259,
            latent_dim=config['cvae']['latent_dim'],
            trajectory_dim=20,  # 10 waypoints × 2D
            hidden_dim=config['cvae']['decoder_hidden_dim'],
            num_layers=config['cvae']['decoder_layers'],
            use_single_actor=True,
        ).to(self.device)
        cvae_state = torch.load(cvae_checkpoint, map_location=self.device)
        if 'cvae_state_dict' in cvae_state:
            decoder_state = {k.replace('decoder.', ''): v for k, v in cvae_state['cvae_state_dict'].items() if k.startswith('decoder.')}
        else:
            decoder_state = cvae_state.get('decoder_state_dict', cvae_state)
        self.decoder.load_state_dict(decoder_state)
        self.decoder.eval()
        
        # Diverse sampler
        self.diverse_sampler = DiverseSampler(
            actor_feature_dim=259,
            latent_dim=config['diverse_sampler']['latent_dim'],
            k_samples=config['diverse_sampler']['k_samples'],
            hidden_dim=64,
            num_layers=3,
            use_single_actor=True,
        ).to(self.device)
        diverse_state = torch.load(diverse_sampler_checkpoint, map_location=self.device)
        if 'diverse_sampler_state_dict' in diverse_state:
            self.diverse_sampler.load_state_dict(diverse_state['diverse_sampler_state_dict'])
        else:
            self.diverse_sampler.load_state_dict(diverse_state)
        self.diverse_sampler.eval()
    
    def predict(
        self,
        bev: torch.Tensor,
        annotation: Optional[torch.Tensor] = None,
        deterministic: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate predictions for a single frame
        
        Args:
            bev: BEV input (2, H, W) or (1, 2, H, W)
            annotation: Optional annotation box (5,) for feature extraction
            deterministic: Whether to use deterministic sampling (epsilon=0)
            
        Returns:
            Dictionary with predictions and intermediate results
        """
        # Add batch dimension if needed
        if bev.dim() == 3:
            bev = bev.unsqueeze(0)
        
        bev = bev.to(self.device)
        
        with torch.no_grad():
            # Extract features
            features = self.backbone(bev)  # (B, 256, H/4, W/4)
            
            # Get actor features
            if annotation is not None:
                # Use annotation
                bbox = annotation.unsqueeze(0).to(self.device) if annotation.dim() == 1 else annotation.to(self.device)
                actor_features = self.feature_extractor.extract_from_annotations(features, bbox)
            else:
                # Use detection
                cls_logits, reg_deltas = self.detection_head(features)
                # TODO: Implement detection post-processing
                # For now, require annotation
                raise ValueError("Annotation required for inference")
            
            # Sample diverse latent codes
            latent_codes, mu, logvar = self.diverse_sampler.sample(
                actor_features,
                deterministic=deterministic,
            )  # (B, K, L)
            
            # Decode all K samples
            B, K, L = latent_codes.shape
            actor_features_expanded = actor_features.unsqueeze(1).expand(-1, K, -1)
            latent_codes_flat = latent_codes.view(-1, L)
            actor_features_flat = actor_features_expanded.contiguous().view(-1, actor_features.shape[1])
            
            pred_trajectories_flat = self.decoder(actor_features_flat, latent_codes_flat)
            pred_trajectories = pred_trajectories_flat.view(B, K, -1, 2)  # (B, K, T, 2)
        
        return {
            'predictions': pred_trajectories.squeeze(0).cpu(),  # (K, T, 2)
            'latent_codes': latent_codes.squeeze(0).cpu(),
            'mu': mu.squeeze(0).cpu(),
            'logvar': logvar.squeeze(0).cpu(),
        }
    
    def evaluate_dataset(
        self,
        dataset: MarineTrajectoryDataset,
    ) -> Dict[str, float]:
        """
        Evaluate on entire dataset
        
        Args:
            dataset: Dataset to evaluate on
            
        Returns:
            Dictionary with average metrics
        """
        all_metrics = []
        
        for i in range(len(dataset)):
            sample = dataset[i]
            bev = sample['bev'].unsqueeze(0)
            gt_trajectory = sample['trajectory']  # (T, 2)
            
            if 'bbox' not in sample:
                continue
            
            annotation = sample['bbox']
            
            # Predict
            results = self.predict(bev, annotation, deterministic=True)
            pred_trajectories = results['predictions']  # (K, T, 2)
            
            # Compute metrics
            metrics = compute_all_metrics(
                pred_trajectories,
                gt_trajectory,
            )
            all_metrics.append(metrics)
        
        # Average metrics
        avg_metrics = {
            'minADE': np.mean([m['minADE'] for m in all_metrics]),
            'minFDE': np.mean([m['minFDE'] for m in all_metrics]),
            'meanSASD': np.mean([m['meanSASD'] for m in all_metrics]),
        }
        
        return avg_metrics

