"""Training script for diverse sampler"""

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
    CVAEDecoder,
    DiverseSampler,
)
from src.data import MarineTrajectoryDataset
from src.training.losses import DiversityLoss


class DiverseSamplerTrainer:
    """Trainer for diverse sampler"""
    
    def __init__(
        self,
        config_path: Path,
        device: str = "cuda",
        cvae_checkpoint: Optional[Path] = None,
    ):
        """
        Args:
            config_path: Path to config file
            device: Device to use
            cvae_checkpoint: Checkpoint for CVAE decoder
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.config = self._load_config(config_path)
        
        # Setup data
        self._setup_data()
        
        # Setup model
        self._setup_model(cvae_checkpoint)
        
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
        train_config = self.config['training']['diverse']
        
        # Training dataset
        self.train_dataset = MarineTrajectoryDataset(
            data_root=Path(data_config['data_root']),
            annotation_path=Path(data_config.get('annotations_path', '')),
            sequence_id=data_config.get('sequence_id', '00'),
            bev_resolution=data_config['bev_resolution'],
            bev_size=tuple(data_config['bev_size']),
            split='train',
            use_augmentation=False,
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
    
    def _setup_model(self, cvae_checkpoint: Optional[Path]):
        """Setup model"""
        model_config = self.config['model']
        data_config = self.config['data']
        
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
            spatial_scale=0.25,
            actor_cnn_channels=model_config['actor_cnn'].get('conv_channels', [256, 256]),
            local_feature_dim=model_config['actor_cnn']['output_dim'],
            global_feature_dim=model_config['actor_cnn']['global_feature_dim'],
        ).to(self.device)
        
        # CVAE Decoder (frozen)
        num_waypoints = data_config.get('num_waypoints', 10)
        self.decoder = CVAEDecoder(
            actor_feature_dim=model_config['actor_cnn'].get('actor_feature_dim', 259),
            latent_dim=model_config['cvae']['latent_dim'],
            trajectory_dim=num_waypoints * 2,
            hidden_dim=model_config['cvae'].get('decoder_hidden_dim', 256),
            num_layers=model_config['cvae']['decoder_layers'],
            use_single_actor=True,
        ).to(self.device)
        
        # Load CVAE checkpoint
        if cvae_checkpoint and cvae_checkpoint.exists():
            checkpoint = torch.load(cvae_checkpoint, map_location=self.device)
            if 'cvae_state_dict' in checkpoint:
                # Full CVAE checkpoint
                cvae_state = checkpoint['cvae_state_dict']
                decoder_state = {k.replace('decoder.', ''): v for k, v in cvae_state.items() if k.startswith('decoder.')}
            else:
                # Decoder-only checkpoint
                decoder_state = checkpoint.get('decoder_state_dict', checkpoint)
            
            self.decoder.load_state_dict(decoder_state)
            print(f"Loaded decoder from {cvae_checkpoint}")
        
        # Freeze all except diverse sampler
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.detection_head.parameters():
            param.requires_grad = False
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        for param in self.decoder.parameters():
            param.requires_grad = False
        
        # Diverse Sampler
        diverse_config = model_config['diverse_sampler']
        self.diverse_sampler = DiverseSampler(
            actor_feature_dim=model_config['actor_cnn'].get('actor_feature_dim', 259),
            latent_dim=model_config['cvae']['latent_dim'],
            k_samples=diverse_config['k_samples'],
            hidden_dim=diverse_config.get('gnn_hidden_dim', 64),
            num_layers=diverse_config.get('gnn_layers', 3),
            use_single_actor=True,
        ).to(self.device)
    
    def _setup_training(self):
        """Setup training components"""
        train_config = self.config['training']['diverse']
        model_config = self.config['model']
        
        # Loss function
        diverse_config = model_config['diverse_sampler']
        self.criterion = DiversityLoss(
            reconstruction_weight=diverse_config.get('reconstruction_weight', 0.02),
            diversity_weight=diverse_config.get('diversity_weight', 10.0),
            kl_weight=diverse_config.get('beta', 0.1),
            diversity_sigma=diverse_config.get('diversity_sigma', 10000.0),
        )
        
        # Optimizer
        if train_config['optimizer'] == 'adam':
            self.optimizer = optim.Adam(
                self.diverse_sampler.parameters(),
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
        self.diverse_sampler.train()
        self.backbone.eval()
        self.detection_head.eval()
        self.feature_extractor.eval()
        self.decoder.eval()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_diversity_loss = 0.0
        total_kl_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")
        
        for batch in pbar:
            bev = batch['bev'].to(self.device)
            trajectory = batch['trajectory'].to(self.device)  # (B, T, 2)
            
            if 'bbox' not in batch or batch['bbox'] is None:
                continue
            
            bbox = batch['bbox'].to(self.device)
            
            # Extract actor features
            with torch.no_grad():
                features = self.backbone(bev)
                actor_features = self.feature_extractor.extract_from_annotations(
                    features, bbox
                )  # (B, 259)
            
            # Sample K diverse latent codes
            latent_codes, mu, logvar = self.diverse_sampler.sample(
                actor_features,
                deterministic=False,
            )  # (B, K, L), (B, K, L), (B, K, L)
            
            # Decode all K samples in parallel
            B, K, L = latent_codes.shape
            actor_features_expanded = actor_features.unsqueeze(1).expand(-1, K, -1)  # (B, K, 259)
            latent_codes_flat = latent_codes.view(-1, L)  # (B*K, L)
            actor_features_flat = actor_features_expanded.contiguous().view(-1, actor_features.shape[1])  # (B*K, 259)
            
            pred_trajectories_flat = self.decoder(actor_features_flat, latent_codes_flat)  # (B*K, 20)
            pred_trajectories = pred_trajectories_flat.view(B, K, -1, 2)  # (B, K, T, 2)
            
            # Compute loss
            loss, recon_loss, diversity_loss, kl_loss = self.criterion(
                pred_trajectories,  # (B, K, T, 2)
                trajectory,  # (B, T, 2)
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
            total_diversity_loss += diversity_loss.item()
            total_kl_loss += kl_loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'recon': f'{recon_loss.item():.4f}',
                'div': f'{diversity_loss.item():.4f}',
                'kl': f'{kl_loss.item():.4f}',
            })
        
        return {
            'loss': total_loss / num_batches if num_batches > 0 else 0.0,
            'recon_loss': total_recon_loss / num_batches if num_batches > 0 else 0.0,
            'diversity_loss': total_diversity_loss / num_batches if num_batches > 0 else 0.0,
            'kl_loss': total_kl_loss / num_batches if num_batches > 0 else 0.0,
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate model"""
        self.diverse_sampler.eval()
        self.backbone.eval()
        self.detection_head.eval()
        self.feature_extractor.eval()
        self.decoder.eval()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_diversity_loss = 0.0
        total_kl_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                bev = batch['bev'].to(self.device)
                trajectory = batch['trajectory'].to(self.device)
                
                if 'bbox' not in batch or batch['bbox'] is None:
                    continue
                
                bbox = batch['bbox'].to(self.device)
                
                # Extract actor features
                features = self.backbone(bev)
                actor_features = self.feature_extractor.extract_from_annotations(
                    features, bbox
                )
                
                # Sample K diverse latent codes
                latent_codes, mu, logvar = self.diverse_sampler.sample(
                    actor_features,
                    deterministic=True,  # Deterministic for validation
                )
                
                # Decode
                B, K, L = latent_codes.shape
                actor_features_expanded = actor_features.unsqueeze(1).expand(-1, K, -1)
                latent_codes_flat = latent_codes.view(-1, L)
                actor_features_flat = actor_features_expanded.contiguous().view(-1, actor_features.shape[1])
                
                pred_trajectories_flat = self.decoder(actor_features_flat, latent_codes_flat)
                pred_trajectories = pred_trajectories_flat.view(B, K, -1, 2)
                
                # Compute loss
                loss, recon_loss, diversity_loss, kl_loss = self.criterion(
                    pred_trajectories,
                    trajectory,
                    mu,
                    logvar,
                )
                
                total_loss += loss.item()
                total_recon_loss += recon_loss.item()
                total_diversity_loss += diversity_loss.item()
                total_kl_loss += kl_loss.item()
                num_batches += 1
        
        return {
            'loss': total_loss / num_batches if num_batches > 0 else 0.0,
            'recon_loss': total_recon_loss / num_batches if num_batches > 0 else 0.0,
            'diversity_loss': total_diversity_loss / num_batches if num_batches > 0 else 0.0,
            'kl_loss': total_kl_loss / num_batches if num_batches > 0 else 0.0,
        }
    
    def save_checkpoint(self, path: Path, is_best: bool = False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'diverse_sampler_state_dict': self.diverse_sampler.state_dict(),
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
        train_config = self.config['training']['diverse']
        save_dir = Path(self.config['training'].get('save_dir', 'checkpoints'))
        save_dir.mkdir(parents=True, exist_ok=True)
        
        early_stopping = train_config.get('early_stopping', {})
        patience = early_stopping.get('patience', 10)
        min_delta = early_stopping.get('min_delta', 1e-5)
        val_freq = train_config.get('val_freq', 5)
        
        print(f"Starting Diverse Sampler training for {train_config['epochs']} epochs...")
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
                      f"Div: {train_metrics['diversity_loss']:.4f}, "
                      f"KL: {train_metrics['kl_loss']:.4f}")
                print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                      f"Recon: {val_metrics['recon_loss']:.4f}, "
                      f"Div: {val_metrics['diversity_loss']:.4f}, "
                      f"KL: {val_metrics['kl_loss']:.4f}")
                
                # Check for improvement
                if val_metrics['loss'] < self.best_val_loss - min_delta:
                    self.best_val_loss = val_metrics['loss']
                    self.patience_counter = 0
                    self.save_checkpoint(save_dir / 'diverse_sampler_checkpoint.pth', is_best=True)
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
                self.save_checkpoint(save_dir / 'diverse_sampler_checkpoint.pth')
            
            print()
        
        print("Diverse Sampler training complete!")


def main():
    parser = argparse.ArgumentParser(description='Train diverse sampler')
    parser.add_argument('--config-dir', type=str, default='configs', help='Path to config directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--cvae-checkpoint', type=str, required=True, help='Path to CVAE checkpoint')
    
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
    trainer = DiverseSamplerTrainer(
        config_path,
        device=args.device,
        cvae_checkpoint=Path(args.cvae_checkpoint),
    )
    trainer.train()


if __name__ == '__main__':
    main()

