"""Loss functions for detection and trajectory prediction"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class DetectionLoss(nn.Module):
    """Loss function for detection head"""
    
    def __init__(
        self,
        cls_loss_weight: float = 1.0,
        reg_loss_weight: float = 1.0,
        use_focal_loss: bool = False,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        hard_negative_ratio: float = 3.0,
    ):
        """
        Args:
            cls_loss_weight: Weight for classification loss
            reg_loss_weight: Weight for regression loss
            use_focal_loss: Whether to use focal loss for classification
            focal_alpha: Focal loss alpha parameter
            focal_gamma: Focal loss gamma parameter
            hard_negative_ratio: Ratio of hard negatives to positives
        """
        super().__init__()
        self.cls_loss_weight = cls_loss_weight
        self.reg_loss_weight = reg_loss_weight
        self.use_focal_loss = use_focal_loss
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.hard_negative_ratio = hard_negative_ratio
    
    def focal_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        alpha: float = 0.25,
        gamma: float = 2.0
    ) -> torch.Tensor:
        """
        Focal loss for classification
        
        Args:
            pred: Predicted logits (N,)
            target: Target labels (N,) 0 or 1
            alpha: Alpha parameter
            gamma: Gamma parameter
            
        Returns:
            Focal loss
        """
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        p_t = torch.exp(-bce)
        focal = alpha * (1 - p_t) ** gamma * bce
        return focal
    
    def smooth_l1_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Smooth L1 loss for regression
        
        Args:
            pred: Predicted values (N, 5)
            target: Target values (N, 5)
            
        Returns:
            Smooth L1 loss
        """
        diff = torch.abs(pred - target)
        mask = diff < 1.0
        loss = torch.where(mask, 0.5 * diff ** 2, diff - 0.5)
        return loss.mean(dim=1)  # Average over 5 parameters
    
    def huber_loss(self, pred: torch.Tensor, target: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
        """
        Huber loss for angle regression
        
        Args:
            pred: Predicted angles (N,)
            target: Target angles (N,)
            delta: Huber loss delta parameter
            
        Returns:
            Huber loss
        """
        diff = pred - target
        # Normalize angle difference to [-π, π]
        diff = ((diff + torch.pi) % (2 * torch.pi)) - torch.pi
        
        abs_diff = torch.abs(diff)
        mask = abs_diff < delta
        loss = torch.where(mask, 0.5 * diff ** 2, delta * (abs_diff - 0.5 * delta))
        return loss
    
    def forward(
        self,
        cls_logits: torch.Tensor,
        reg_deltas: torch.Tensor,
        cls_targets: torch.Tensor,
        reg_targets: torch.Tensor,
        pos_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute detection loss
        
        Args:
            cls_logits: Classification logits (B, num_anchors, H, W)
            reg_deltas: Regression deltas (B, num_anchors, H, W, 5)
            cls_targets: Classification targets (B, num_anchors, H, W) 0 or 1
            reg_targets: Regression targets (B, num_anchors, H, W, 5)
            pos_mask: Positive anchor mask (B, num_anchors, H, W)
            
        Returns:
            Tuple of (total_loss, cls_loss, reg_loss)
        """
        B, num_anchors, H, W = cls_logits.shape
        
        # Flatten
        cls_logits_flat = cls_logits.view(-1)  # (B*num_anchors*H*W,)
        cls_targets_flat = cls_targets.view(-1)
        pos_mask_flat = pos_mask.view(-1)
        
        # Classification loss
        if self.use_focal_loss:
            cls_loss = self.focal_loss(cls_logits_flat, cls_targets_flat, self.focal_alpha, self.focal_gamma)
        else:
            cls_loss = F.binary_cross_entropy_with_logits(cls_logits_flat, cls_targets_flat, reduction='none')
        
        # Hard negative mining
        num_pos = pos_mask_flat.sum().item()
        if num_pos > 0:
            neg_mask = ~pos_mask_flat
            neg_loss = cls_loss[neg_mask]
            
            if len(neg_loss) > 0:
                # Select top-k hard negatives
                num_hard_neg = min(int(num_pos * self.hard_negative_ratio), len(neg_loss))
                _, hard_neg_indices = torch.topk(neg_loss, num_hard_neg)
                
                # Create mask for selected negatives
                neg_mask_flat = neg_mask.clone()
                neg_mask_flat[neg_mask] = False
                neg_mask_flat[neg_mask][hard_neg_indices] = True
                
                # Combine positive and hard negative masks
                cls_mask = pos_mask_flat | neg_mask_flat
            else:
                cls_mask = pos_mask_flat
        else:
            cls_mask = pos_mask_flat
        
        cls_loss = cls_loss[cls_mask].mean()
        
        # Regression loss (only on positive anchors)
        reg_deltas_flat = reg_deltas.view(-1, 5)  # (B*num_anchors*H*W, 5)
        reg_targets_flat = reg_targets.view(-1, 5)
        
        if pos_mask_flat.sum() > 0:
            # Smooth L1 for x, y, w, h
            reg_loss_xywh = self.smooth_l1_loss(
                reg_deltas_flat[pos_mask_flat, :4],
                reg_targets_flat[pos_mask_flat, :4]
            )
            
            # Huber loss for angle
            reg_loss_angle = self.huber_loss(
                reg_deltas_flat[pos_mask_flat, 4],
                reg_targets_flat[pos_mask_flat, 4]
            )
            
            reg_loss = reg_loss_xywh.mean() + reg_loss_angle.mean()
        else:
            reg_loss = torch.tensor(0.0, device=cls_logits.device)
        
        # Total loss
        total_loss = self.cls_loss_weight * cls_loss + self.reg_loss_weight * reg_loss
        
        return total_loss, cls_loss, reg_loss


class CVAELoss(nn.Module):
    """Loss function for CVAE training"""
    
    def __init__(self, beta: float = 0.1, huber_delta: float = 1.0):
        """
        Args:
            beta: Weight for KL divergence term
            huber_delta: Delta parameter for Huber loss
        """
        super().__init__()
        self.beta = beta
        self.huber_delta = huber_delta
    
    def huber_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Huber loss for trajectory reconstruction
        
        Args:
            pred: Predicted trajectory (B, T, 2)
            target: Target trajectory (B, T, 2)
            
        Returns:
            Huber loss
        """
        diff = pred - target
        abs_diff = torch.abs(diff)
        mask = abs_diff < self.huber_delta
        loss = torch.where(mask, 0.5 * diff ** 2, self.huber_delta * (abs_diff - 0.5 * self.huber_delta))
        return loss.mean()
    
    def kl_divergence(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        KL divergence between q(z|x,y) and N(0,I)
        
        Args:
            mu: Mean (B, latent_dim)
            logvar: Log variance (B, latent_dim)
            
        Returns:
            KL divergence
        """
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return kl.mean()
    
    def forward(
        self,
        pred_trajectory: torch.Tensor,
        target_trajectory: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute CVAE loss
        
        Args:
            pred_trajectory: Predicted trajectory (B, T, 2)
            target_trajectory: Target trajectory (B, T, 2)
            mu: Encoder mean (B, latent_dim)
            logvar: Encoder log variance (B, latent_dim)
            
        Returns:
            Tuple of (total_loss, recon_loss, kl_loss)
        """
        recon_loss = self.huber_loss(pred_trajectory, target_trajectory)
        kl_loss = self.kl_divergence(mu, logvar)
        
        total_loss = recon_loss + self.beta * kl_loss
        
        return total_loss, recon_loss, kl_loss


class DiversityLoss(nn.Module):
    """Loss function for diverse sampler training"""
    
    def __init__(
        self,
        reconstruction_weight: float = 0.02,
        diversity_weight: float = 10.0,
        kl_weight: float = 0.1,
        diversity_sigma: float = 10000.0,
    ):
        """
        Args:
            reconstruction_weight: Weight for reconstruction term
            diversity_weight: Weight for diversity term
            kl_weight: Weight for KL divergence term
            diversity_sigma: Sigma parameter for diversity term
        """
        super().__init__()
        self.reconstruction_weight = reconstruction_weight
        self.diversity_weight = diversity_weight
        self.kl_weight = kl_weight
        self.diversity_sigma = diversity_sigma
    
    def forward(
        self,
        pred_trajectories: torch.Tensor,  # (B, K, T, 2)
        target_trajectory: torch.Tensor,  # (B, T, 2)
        mu: torch.Tensor,  # (B, K, latent_dim)
        logvar: torch.Tensor,  # (B, K, latent_dim)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute diversity loss
        
        Args:
            pred_trajectories: K predicted trajectories (B, K, T, 2)
            target_trajectory: Target trajectory (B, T, 2)
            mu: Means for each sample (B, K, latent_dim)
            logvar: Log variances for each sample (B, K, latent_dim)
            
        Returns:
            Tuple of (total_loss, recon_loss, diversity_loss, kl_loss)
        """
        B, K, T, _ = pred_trajectories.shape
        
        # Reconstruction loss: min_k L2(Y_k, Y_gt)
        target_expanded = target_trajectory.unsqueeze(1)  # (B, 1, T, 2)
        l2_distances = torch.sum((pred_trajectories - target_expanded) ** 2, dim=(2, 3))  # (B, K)
        recon_loss = l2_distances.min(dim=1)[0].mean()
        
        # Diversity loss: -Σ_{i≠j} L2(Y_i, Y_j)
        diversity_loss = 0.0
        for i in range(K):
            for j in range(i + 1, K):
                l2_diff = torch.sum((pred_trajectories[:, i] - pred_trajectories[:, j]) ** 2, dim=(1, 2))
                diversity_loss = diversity_loss - torch.exp(-l2_diff / self.diversity_sigma).mean()
        diversity_loss = diversity_loss / (K * (K - 1) / 2)
        
        # KL loss: Σ_k KL(p(Z_k|X) || N(0,I))
        kl_loss = 0.0
        for k in range(K):
            kl = -0.5 * torch.sum(1 + logvar[:, k] - mu[:, k].pow(2) - logvar[:, k].exp(), dim=1)
            kl_loss = kl_loss + kl.mean()
        kl_loss = kl_loss / K
        
        # Total loss
        total_loss = (
            self.reconstruction_weight * recon_loss +
            self.diversity_weight * diversity_loss +
            self.kl_weight * kl_loss
        )
        
        return total_loss, recon_loss, diversity_loss, kl_loss

