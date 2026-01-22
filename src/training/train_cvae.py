"""Training script for CVAE"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import yaml
import argparse
from tqdm import tqdm
import numpy as np
from typing import Dict, Optional

from src.models import (
    LookOutBackbone,
    DetectionHead,
    ActorFeatureExtractor,
    CVAE,
)
from src.data import MarineTrajectoryDataset
from src.training.losses import CVAELoss


class CVAETrainer:
    """Trainer for CVAE"""
    
    def __init__(
        self,
        config_path: Path,
        device: str = "cuda",
        backbone_checkpoint: Optional[Path] = None,
        detection_checkpoint: Optional[Path] = None,
    ):
        """
        Args:
            config_path: Path to config file
            device: Device to use
            backbone_checkpoint: Optional checkpoint for backbone
            detection_checkpoint: Optional checkpoint for detection head
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.config = self._load_config(config_path)
        
        # Setup data
        self._setup_data()
        
        # Setup model
        self._setup_model(backbone_checkpoint, detection_checkpoint)
        
        # Setup training
        self._setup_training()
    
    def _load_config(self, config_path: Path) -> Dict:
        """Load configuration"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _setup_data(self):
        """Setup data loaders"""
        data_config = self.config['data']
        train_config = self.config['training']['cvae']
        
        # Training dataset
        self.train_dataset = MarineTrajectoryDataset(
            data_root=Path(data_config['data_root']),
            annotation_path=Path(data_config.get('annotations_path', '')),
            sequence_id=data_config.get('sequence_id', '00'),
            bev_resolution=data_config['bev_resolution'],
            bev_size=tuple(data_config['bev_size']),
            split='train',
            use_augmentation=False,  # No augmentation for trajectory prediction
        )
        
        # Validation dataset
        self.val_dataset = MarineTrajectoryDataset(
            data_root=Path(data_config['data_root']),
            annotation_path=Path(data_config.get('annotations_path', '')),
            sequence_id=data_config.get('sequence_id', '00'),
            bev_resolution=data_config['bev_resolution'],
            bev_size=tuple(data_config['bev_size']),
            split='val',
            use_augmentation=False,
        )
        
        # Data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=train_config['batch_size'],
            shuffle=True,
            num_workers=self.config['training'].get('num_workers', 4),
            pin_memory=self.config['training'].get('pin_memory', True),
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=train_config['batch_size'],
            shuffle=False,
            num_workers=self.config['training'].get('num_workers', 4),
            pin_memory=self.config['training'].get('pin_memory', True),
        )
    
    def _setup_model(self, backbone_checkpoint: Optional[Path], detection_checkpoint: Optional[Path]):
        """Setup model"""
        model_config = self.config['model']
        
        # Backbone (frozen)
        self.backbone = LookOutBackbone(
            lidar_channels=model_config['backbone']['lidar_channels'],
            lidar_strides=model_config['backbone'].get('lidar_strides', [1, 2, 2, 2]),
            lidar_layers=model_config['backbone'].get('lidar_layers', [2, 2, 3, 6]),
            radar_channels=model_config['backbone']['radar_channels'],
            radar_strides=model_config['backbone'].get('radar_strides', [1, 2, 2, 2]),
            radar_layers=model_config['backbone'].get('radar_layers', [2, 2, 3, 3]),
            fusion_channels=model_config['backbone']['fusion_channels'],
            fusion_layers=model_config['backbone'].get('fusion_layers', 4),
            use_groupnorm=model_config['backbone'].get('use_groupnorm', True),
            num_groups=model_config['backbone'].get('groupnorm_groups', 32),
        ).to(self.device)
        
        # Detection head (frozen)
        self.detection_head = DetectionHead(
            in_channels=model_config['backbone']['fusion_channels'],
            num_anchors=model_config['detection']['num_anchors'],
            num_classes=model_config['detection']['num_classes'],
        ).to(self.device)
        
        # Actor feature extractor (frozen)
        self.feature_extractor = ActorFeatureExtractor(
            feature_channels=model_config['backbone']['fusion_channels'],
            roi_size=tuple(model_config['actor_cnn']['roi_size']),
            spatial_scale=0.25,  # 4x downsampling
            actor_cnn_channels=model_config['actor_cnn'].get('conv_channels', [256, 256]),
            local_feature_dim=model_config['actor_cnn']['output_dim'],
            global_feature_dim=model_config['actor_cnn']['global_feature_dim'],
        ).to(self.device)
        
        # Load checkpoints if provided
        if backbone_checkpoint and backbone_checkpoint.exists():
            checkpoint = torch.load(backbone_checkpoint, map_location=self.device)
            self.backbone.load_state_dict(checkpoint.get('backbone_state_dict', checkpoint))
            print(f"Loaded backbone from {backbone_checkpoint}")
        
        if detection_checkpoint and detection_checkpoint.exists():
            checkpoint = torch.load(detection_checkpoint, map_location=self.device)
            self.detection_head.load_state_dict(checkpoint.get('detection_head_state_dict', checkpoint))
            print(f"Loaded detection head from {detection_checkpoint}")
        
        # Freeze backbone and detection
        if self.config['training']['cvae'].get('freeze_backbone', True):
            for param in self.backbone.parameters():
                param.requires_grad = False
            for param in self.detection_head.parameters():
                param.requires_grad = False
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
        
        # CVAE
        num_waypoints = data_config.get('num_waypoints', 10)
        self.cvae = CVAE(
            actor_feature_dim=model_config['actor_cnn'].get('actor_feature_dim', 259),
            trajectory_dim=num_waypoints * 2,  # 10 waypoints × 2D
            latent_dim=model_config['cvae']['latent_dim'],
            encoder_hidden_dim=model_config['cvae'].get('encoder_hidden_dim', 256),
            encoder_layers=model_config['cvae']['encoder_layers'],
            decoder_hidden_dim=model_config['cvae'].get('decoder_hidden_dim', 256),
            decoder_layers=model_config['cvae']['decoder_layers'],
            use_single_actor=True,
        ).to(self.device)
    
    def _setup_training(self):
        """Setup training components"""
        train_config = self.config['training']['cvae']
        model_config = self.config['model']
        
        # Loss function
        self.criterion = CVAELoss(
            beta=model_config['cvae']['beta'],
            huber_delta=model_config['cvae'].get('huber_delta', 1.0),
        )
        
        # Optimizer
        if train_config['optimizer'] == 'adam':
            self.optimizer = optim.Adam(
                self.cvae.parameters(),
                lr=train_config['learning_rate'],
                weight_decay=train_config.get('weight_decay', 1e-5),
            )
        else:
            raise ValueError(f"Unknown optimizer: {train_config['optimizer']}")
        
        # Scheduler (if specified)
        self.scheduler = None
        if train_config.get('scheduler'):
            if train_config['scheduler'] == 'cosine':
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=train_config['epochs'],
                )
            elif train_config['scheduler'] == 'step':
                self.scheduler = optim.lr_scheduler.StepLR(
                    self.optimizer,
                    step_size=train_config['scheduler_params'].get('step_size', 10),
                    gamma=train_config['scheduler_params'].get('gamma', 0.1),
                )
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.cvae.train()
        self.backbone.eval()
        self.detection_head.eval()
        self.feature_extractor.eval()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")
        
        for batch in pbar:
            bev = batch['bev'].to(self.device)
            trajectory = batch['trajectory'].to(self.device)  # (B, T, 2)
            
            # Get actor features
            if 'bbox' in batch and batch['bbox'] is not None:
                # Use annotations for training
                bbox = batch['bbox'].to(self.device)  # (B, 5)
                
                # Extract features
                with torch.no_grad():
                    features = self.backbone(bev)  # (B, 256, H/4, W/4)
                    actor_features = self.feature_extractor.extract_from_annotations(
                        features, bbox
                    )  # (B, 259)
            else:
                # Skip if no annotation
                continue
            
            # Reshape trajectory: (B, T, 2) -> (B, T*2)
            trajectory_flat = trajectory.view(trajectory.shape[0], -1)  # (B, 20)
            
            # Forward pass
            pred_trajectory, mu, logvar = self.cvae(
                actor_features,
                trajectory=trajectory_flat,
                sample_latent=True,
            )
            
            # Reshape for loss: (B, 20) -> (B, 10, 2)
            pred_trajectory_reshaped = pred_trajectory.view(-1, trajectory.shape[1], 2)
            
            # Compute loss
            loss, recon_loss, kl_loss = self.criterion(
                pred_trajectory_reshaped,
                trajectory,
                mu,
                logvar,
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'recon': f'{recon_loss.item():.4f}',
                'kl': f'{kl_loss.item():.4f}',
            })
        
        return {
            'loss': total_loss / num_batches if num_batches > 0 else 0.0,
            'recon_loss': total_recon_loss / num_batches if num_batches > 0 else 0.0,
            'kl_loss': total_kl_loss / num_batches if num_batches > 0 else 0.0,
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate model"""
        self.cvae.eval()
        self.backbone.eval()
        self.detection_head.eval()
        self.feature_extractor.eval()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                bev = batch['bev'].to(self.device)
                trajectory = batch['trajectory'].to(self.device)
                
                if 'bbox' not in batch or batch['bbox'] is None:
                    continue
                
                bbox = batch['bbox'].to(self.device)
                
                # Extract features
                features = self.backbone(bev)
                actor_features = self.feature_extractor.extract_from_annotations(
                    features, bbox
                )
                
                # Reshape trajectory
                trajectory_flat = trajectory.view(trajectory.shape[0], -1)
                
                # Forward pass
                pred_trajectory, mu, logvar = self.cvae(
                    actor_features,
                    trajectory=trajectory_flat,
                    sample_latent=True,
                )
                
                # Reshape for loss
                pred_trajectory_reshaped = pred_trajectory.view(-1, trajectory.shape[1], 2)
                
                # Compute loss
                loss, recon_loss, kl_loss = self.criterion(
                    pred_trajectory_reshaped,
                    trajectory,
                    mu,
                    logvar,
                )
                
                total_loss += loss.item()
                total_recon_loss += recon_loss.item()
                total_kl_loss += kl_loss.item()
                num_batches += 1
        
        return {
            'loss': total_loss / num_batches if num_batches > 0 else 0.0,
            'recon_loss': total_recon_loss / num_batches if num_batches > 0 else 0.0,
            'kl_loss': total_kl_loss / num_batches if num_batches > 0 else 0.0,
        }
    
    def save_checkpoint(self, path: Path, is_best: bool = False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'cvae_state_dict': self.cvae.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = path.parent / f"{path.stem}_best{path.suffix}"
            torch.save(checkpoint, best_path)
    
    def train(self):
        """Main training loop"""
        train_config = self.config['training']['cvae']
        save_dir = Path(self.config['training'].get('save_dir', 'checkpoints'))
        save_dir.mkdir(parents=True, exist_ok=True)
        
        early_stopping = train_config.get('early_stopping', {})
        patience = early_stopping.get('patience', 15)
        min_delta = early_stopping.get('min_delta', 1e-5)
        val_freq = train_config.get('val_freq', 5)
        
        print(f"Starting CVAE training for {train_config['epochs']} epochs...")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_dataset)}")
        print(f"Validation samples: {len(self.val_dataset)}")
        print()
        
        for epoch in range(train_config['epochs']):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            if (epoch + 1) % val_freq == 0:
                val_metrics = self.validate()
                
                print(f"\nEpoch {epoch+1}/{train_config['epochs']}")
                print(f"Train - Loss: {train_metrics['loss']:.4f}, "
                      f"Recon: {train_metrics['recon_loss']:.4f}, "
                      f"KL: {train_metrics['kl_loss']:.4f}")
                print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                      f"Recon: {val_metrics['recon_loss']:.4f}, "
                      f"KL: {val_metrics['kl_loss']:.4f}")
                
                # Check for improvement
                if val_metrics['loss'] < self.best_val_loss - min_delta:
                    self.best_val_loss = val_metrics['loss']
                    self.patience_counter = 0
                    self.save_checkpoint(save_dir / 'cvae_checkpoint.pth', is_best=True)
                    print("✓ New best model saved!")
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= patience:
                        print(f"Early stopping triggered after {epoch+1} epochs")
                        break
            else:
                print(f"\nEpoch {epoch+1}/{train_config['epochs']} - "
                      f"Loss: {train_metrics['loss']:.4f}")
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % val_freq == 0:
                self.save_checkpoint(save_dir / 'cvae_checkpoint.pth')
            
            print()
        
        print("CVAE training complete!")


def main():
    parser = argparse.ArgumentParser(description='Train CVAE')
    parser.add_argument('--config-dir', type=str, default='configs', help='Path to config directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--backbone-checkpoint', type=str, default=None, help='Path to backbone checkpoint')
    parser.add_argument('--detection-checkpoint', type=str, default=None, help='Path to detection checkpoint')
    
    args = parser.parse_args()
    
    # Merge configs
    config_dir = Path(args.config_dir)
    data_config = yaml.safe_load(open(config_dir / 'data.yaml'))
    model_config = yaml.safe_load(open(config_dir / 'model.yaml'))
    training_config = yaml.safe_load(open(config_dir / 'training.yaml'))
    
    config = {
        'data': data_config,
        'model': model_config,
        'training': training_config,
    }
    
    # Save merged config
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config, f)
        config_path = Path(f.name)
    
    # Train
    trainer = CVAETrainer(
        config_path,
        device=args.device,
        backbone_checkpoint=Path(args.backbone_checkpoint) if args.backbone_checkpoint else None,
        detection_checkpoint=Path(args.detection_checkpoint) if args.detection_checkpoint else None,
    )
    trainer.train()


if __name__ == '__main__':
    main()

