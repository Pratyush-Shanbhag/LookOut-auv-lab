"""Evaluation metrics for trajectory prediction"""

import torch
import numpy as np
from typing import Tuple


def compute_displacement_error(
    pred_trajectory: torch.Tensor,
    gt_trajectory: torch.Tensor,
) -> torch.Tensor:
    """
    Compute displacement error at each timestep
    
    Args:
        pred_trajectory: Predicted trajectory (T, 2) or (B, T, 2)
        gt_trajectory: Ground truth trajectory (T, 2) or (B, T, 2)
        
    Returns:
        Displacement errors (T,) or (B, T)
    """
    diff = pred_trajectory - gt_trajectory
    errors = torch.norm(diff, dim=-1)  # (T,) or (B, T)
    return errors


def minADE(
    pred_trajectories: torch.Tensor,
    gt_trajectory: torch.Tensor,
) -> float:
    """
    Minimum Average Displacement Error
    
    Computes the minimum over K samples of the average displacement error.
    
    Args:
        pred_trajectories: K predicted trajectories (K, T, 2) or (B, K, T, 2)
        gt_trajectory: Ground truth trajectory (T, 2) or (B, T, 2)
        
    Returns:
        minADE value (scalar)
    """
    if pred_trajectories.dim() == 3:
        # Single sample: (K, T, 2), (T, 2)
        K, T, _ = pred_trajectories.shape
        gt_expanded = gt_trajectory.unsqueeze(0).expand(K, -1, -1)  # (K, T, 2)
    else:
        # Batch: (B, K, T, 2), (B, T, 2)
        B, K, T, _ = pred_trajectories.shape
        gt_expanded = gt_trajectory.unsqueeze(1).expand(-1, K, -1, -1)  # (B, K, T, 2)
    
    # Compute displacement errors
    errors = compute_displacement_error(pred_trajectories, gt_expanded)  # (K, T) or (B, K, T)
    
    # Average over time
    ade_per_sample = errors.mean(dim=-1)  # (K,) or (B, K)
    
    # Minimum over samples
    min_ade = ade_per_sample.min(dim=0)[0]  # () or (B,)
    
    # Average over batch if needed
    if min_ade.dim() > 0:
        min_ade = min_ade.mean()
    
    return min_ade.item()


def minFDE(
    pred_trajectories: torch.Tensor,
    gt_trajectory: torch.Tensor,
) -> float:
    """
    Minimum Final Displacement Error
    
    Computes the minimum over K samples of the final displacement error.
    
    Args:
        pred_trajectories: K predicted trajectories (K, T, 2) or (B, K, T, 2)
        gt_trajectory: Ground truth trajectory (T, 2) or (B, T, 2)
        
    Returns:
        minFDE value (scalar)
    """
    if pred_trajectories.dim() == 3:
        # Single sample: (K, T, 2), (T, 2)
        K = pred_trajectories.shape[0]
        pred_final = pred_trajectories[:, -1, :]  # (K, 2)
        gt_final = gt_trajectory[-1, :].unsqueeze(0).expand(K, -1)  # (K, 2)
    else:
        # Batch: (B, K, T, 2), (B, T, 2)
        B, K = pred_trajectories.shape[:2]
        pred_final = pred_trajectories[:, :, -1, :]  # (B, K, 2)
        gt_final = gt_trajectory[:, -1, :].unsqueeze(1).expand(-1, K, -1)  # (B, K, 2)
    
    # Compute final displacement errors
    diff = pred_final - gt_final
    fde_per_sample = torch.norm(diff, dim=-1)  # (K,) or (B, K)
    
    # Minimum over samples
    min_fde = fde_per_sample.min(dim=0)[0]  # () or (B,)
    
    # Average over batch if needed
    if min_fde.dim() > 0:
        min_fde = min_fde.mean()
    
    return min_fde.item()


def meanSASD(
    pred_trajectories: torch.Tensor,
) -> float:
    """
    Mean Scene Average Self-Distance (diversity metric)
    
    Computes the average pairwise distance between K predicted trajectories.
    
    Args:
        pred_trajectories: K predicted trajectories (K, T, 2) or (B, K, T, 2)
        
    Returns:
        meanSASD value (scalar)
    """
    if pred_trajectories.dim() == 3:
        # Single sample: (K, T, 2)
        K, T, _ = pred_trajectories.shape
        
        # Flatten trajectories: (K, T*2)
        trajectories_flat = pred_trajectories.view(K, -1)
        
        # Compute pairwise distances
        distances = []
        for i in range(K):
            for j in range(i + 1, K):
                dist = torch.norm(trajectories_flat[i] - trajectories_flat[j])
                distances.append(dist)
        
        if len(distances) == 0:
            return 0.0
        
        mean_sasd = torch.stack(distances).mean().item()
    else:
        # Batch: (B, K, T, 2)
        B, K, T, _ = pred_trajectories.shape
        
        # Flatten trajectories: (B, K, T*2)
        trajectories_flat = pred_trajectories.view(B, K, -1)
        
        # Compute pairwise distances for each batch
        batch_distances = []
        for b in range(B):
            distances = []
            for i in range(K):
                for j in range(i + 1, K):
                    dist = torch.norm(trajectories_flat[b, i] - trajectories_flat[b, j])
                    distances.append(dist)
            if len(distances) > 0:
                batch_distances.append(torch.stack(distances).mean())
        
        if len(batch_distances) == 0:
            return 0.0
        
        mean_sasd = torch.stack(batch_distances).mean().item()
    
    return mean_sasd


def compute_all_metrics(
    pred_trajectories: torch.Tensor,
    gt_trajectory: torch.Tensor,
) -> dict:
    """
    Compute all metrics at once
    
    Args:
        pred_trajectories: K predicted trajectories (K, T, 2) or (B, K, T, 2)
        gt_trajectory: Ground truth trajectory (T, 2) or (B, T, 2)
        
    Returns:
        Dictionary with metrics
    """
    metrics = {
        'minADE': minADE(pred_trajectories, gt_trajectory),
        'minFDE': minFDE(pred_trajectories, gt_trajectory),
        'meanSASD': meanSASD(pred_trajectories),
    }
    
    return metrics

