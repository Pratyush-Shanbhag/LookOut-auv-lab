"""Training script for detection head"""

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

from src.models import LookOutBackbone, DetectionHead
from src.data import MarineTrajectoryDataset
from src.training.losses import DetectionLoss
from src.training.anchor_matching import create_anchor_targets
from src.utils.geometry import generate_anchors


class DetectionTrainer:
    """Trainer for detection head"""
    
    def __init__(
        self,
        config_path: Path,
        device: str = "cuda",
    ):
        """
        Args:
            config_path: Path to config file
            device: Device to use
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.config = self._load_config(config_path)
        
        # Setup data
        self._setup_data()
        
        # Setup model
        self._setup_model()
        
        # Setup training
        self._setup_training()
        
        # Setup anchors
        self._setup_anchors()
    
    def _load_config(self, config_path: Path) -> Dict:
        """Load configuration"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _setup_data(self):
        """Setup data loaders"""
        data_config = self.config['data']
        train_config = self.config['training']['detection']
        
        # Training dataset
        self.train_dataset = MarineTrajectoryDataset(
            data_root=Path(data_config['data_root']),
            annotation_path=Path(data_config.get('annotations_path', '')),
            sequence_id=data_config.get('sequence_id', '00'),
            bev_resolution=data_config['bev_resolution'],
            bev_size=tuple(data_config['bev_size']),
            split='train',
            use_augmentation=data_config.get('use_augmentation', True),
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
    
    def _setup_model(self):
        """Setup model"""
        model_config = self.config['model']
        
        # Backbone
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
        
        # Detection head
        self.detection_head = DetectionHead(
            in_channels=model_config['backbone']['fusion_channels'],
            num_anchors=model_config['detection']['num_anchors'],
            num_classes=model_config['detection']['num_classes'],
        ).to(self.device)
        
        # Combined model (for parameter access)
        self.model = nn.ModuleDict({
            'backbone': self.backbone,
            'detection_head': self.detection_head,
        })
    
    def _setup_training(self):
        """Setup training components"""
        train_config = self.config['training']['detection']
        model_config = self.config['model']
        
        # Loss function
        self.criterion = DetectionLoss(
            cls_loss_weight=model_config['detection'].get('cls_loss_weight', 1.0),
            reg_loss_weight=model_config['detection'].get('reg_loss_weight', 1.0),
            use_focal_loss=model_config['detection'].get('use_focal_loss', False),
            focal_alpha=model_config['detection'].get('focal_alpha', 0.25),
            focal_gamma=model_config['detection'].get('focal_gamma', 2.0),
        )
        
        # Optimizer
        if train_config['optimizer'] == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=train_config['learning_rate'],
                weight_decay=train_config.get('weight_decay', 1e-4),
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
    
    def _setup_anchors(self):
        """Setup anchor generation"""
        data_config = self.config['data']
        model_config = self.config['model']
        
        # Feature map size (4x downsampled)
        feature_size = (
            data_config['bev_size'][0] // 4,
            data_config['bev_size'][1] // 4,
        )
        
        # Generate anchors for feature map (4x downsampled)
        # Anchor stride in BEV coordinates = feature_resolution
        feature_resolution = data_config['bev_resolution'] * 4  # 4x downsampling
        
        self.anchors = generate_anchors(
            bev_size=feature_size,
            bev_resolution=feature_resolution,
            scales=model_config['detection']['anchor_scales'],
            ratios=model_config['detection']['anchor_ratios'],
        ).to(self.device)
        
        self.num_anchors = model_config['detection']['num_anchors']
        self.feature_size = feature_size
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        total_cls_loss = 0.0
        total_reg_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")
        
        for batch in pbar:
            bev = batch['bev'].to(self.device)
            
            # Get ground truth boxes
            if 'bbox' in batch:
                gt_boxes = batch['bbox'].unsqueeze(0)  # (1, 5) -> (1, 1, 5)
            else:
                # Skip if no annotation
                continue
            
            # Forward pass
            features = self.backbone(bev)  # (B, 256, H/4, W/4)
            cls_logits, reg_deltas = self.detection_head(features)
            
            # Create targets
            B = bev.shape[0]
            cls_targets_list = []
            reg_targets_list = []
            pos_mask_list = []
            
            for b in range(B):
                if 'bbox' in batch and batch['bbox'] is not None:
                    gt_box = batch['bbox'][b:b+1].to(self.device)  # (1, 5)
                    cls_t, reg_t, pos_m = create_anchor_targets(
                        self.anchors,
                        gt_box,
                        self.feature_size,
                        self.num_anchors,
                    )
                else:
                    # No ground truth
                    cls_t = torch.zeros(self.num_anchors, *self.feature_size, device=self.device)
                    reg_t = torch.zeros(self.num_anchors, *self.feature_size, 5, device=self.device)
                    pos_m = torch.zeros(self.num_anchors, *self.feature_size, dtype=torch.bool, device=self.device)
                
                cls_targets_list.append(cls_t)
                reg_targets_list.append(reg_t)
                pos_mask_list.append(pos_m)
            
            cls_targets = torch.stack(cls_targets_list, dim=0)  # (B, num_anchors, H, W)
            reg_targets = torch.stack(reg_targets_list, dim=0)  # (B, num_anchors, H, W, 5)
            pos_mask = torch.stack(pos_mask_list, dim=0)  # (B, num_anchors, H, W)
            
            # Compute loss
            loss, cls_loss, reg_loss = self.criterion(
                cls_logits, reg_deltas, cls_targets, reg_targets, pos_mask
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            total_cls_loss += cls_loss.item()
            total_reg_loss += reg_loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'cls': f'{cls_loss.item():.4f}',
                'reg': f'{reg_loss.item():.4f}',
            })
        
        return {
            'loss': total_loss / num_batches if num_batches > 0 else 0.0,
            'cls_loss': total_cls_loss / num_batches if num_batches > 0 else 0.0,
            'reg_loss': total_reg_loss / num_batches if num_batches > 0 else 0.0,
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()
        
        total_loss = 0.0
        total_cls_loss = 0.0
        total_reg_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                bev = batch['bev'].to(self.device)
                
                if 'bbox' not in batch:
                    continue
                
                # Forward pass
                features = self.backbone(bev)
                cls_logits, reg_deltas = self.detection_head(features)
                
                # Create targets
                B = bev.shape[0]
                cls_targets_list = []
                reg_targets_list = []
                pos_mask_list = []
                
                for b in range(B):
                    if batch['bbox'] is not None:
                        gt_box = batch['bbox'][b:b+1].to(self.device)
                        cls_t, reg_t, pos_m = create_anchor_targets(
                            self.anchors,
                            gt_box,
                            self.feature_size,
                            self.num_anchors,
                        )
                    else:
                        cls_t = torch.zeros(self.num_anchors, *self.feature_size, device=self.device)
                        reg_t = torch.zeros(self.num_anchors, *self.feature_size, 5, device=self.device)
                        pos_m = torch.zeros(self.num_anchors, *self.feature_size, dtype=torch.bool, device=self.device)
                    
                    cls_targets_list.append(cls_t)
                    reg_targets_list.append(reg_t)
                    pos_mask_list.append(pos_m)
                
                cls_targets = torch.stack(cls_targets_list, dim=0)
                reg_targets = torch.stack(reg_targets_list, dim=0)
                pos_mask = torch.stack(pos_mask_list, dim=0)
                
                # Compute loss
                loss, cls_loss, reg_loss = self.criterion(
                    cls_logits, reg_deltas, cls_targets, reg_targets, pos_mask
                )
                
                total_loss += loss.item()
                total_cls_loss += cls_loss.item()
                total_reg_loss += reg_loss.item()
                num_batches += 1
        
        return {
            'loss': total_loss / num_batches if num_batches > 0 else 0.0,
            'cls_loss': total_cls_loss / num_batches if num_batches > 0 else 0.0,
            'reg_loss': total_reg_loss / num_batches if num_batches > 0 else 0.0,
        }
    
    def save_checkpoint(self, path: Path, is_best: bool = False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'backbone_state_dict': self.backbone.state_dict(),
            'detection_head_state_dict': self.detection_head.state_dict(),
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
        train_config = self.config['training']['detection']
        save_dir = Path(self.config['training'].get('save_dir', 'checkpoints'))
        save_dir.mkdir(parents=True, exist_ok=True)
        
        early_stopping = train_config.get('early_stopping', {})
        patience = early_stopping.get('patience', 10)
        min_delta = early_stopping.get('min_delta', 1e-4)
        val_freq = train_config.get('val_freq', 5)
        
        print(f"Starting training for {train_config['epochs']} epochs...")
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
                      f"Cls: {train_metrics['cls_loss']:.4f}, "
                      f"Reg: {train_metrics['reg_loss']:.4f}")
                print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                      f"Cls: {val_metrics['cls_loss']:.4f}, "
                      f"Reg: {val_metrics['reg_loss']:.4f}")
                
                # Check for improvement
                if val_metrics['loss'] < self.best_val_loss - min_delta:
                    self.best_val_loss = val_metrics['loss']
                    self.patience_counter = 0
                    self.save_checkpoint(save_dir / 'checkpoint.pth', is_best=True)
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
                self.save_checkpoint(save_dir / 'checkpoint.pth')
            
            print()
        
        print("Training complete!")


def main():
    parser = argparse.ArgumentParser(description='Train detection head')
    parser.add_argument('--config-dir', type=str, default='configs', help='Path to config directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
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
    trainer = DetectionTrainer(config_path, device=args.device)
    trainer.train()


if __name__ == '__main__':
    main()

