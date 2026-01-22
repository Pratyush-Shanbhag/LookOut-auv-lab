"""Diverse Sampler for generating K diverse latent codes"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

from .sim import SceneInteractionModule, SingleActorSIM


class DiverseSampler(nn.Module):
    """Diverse Sampler that generates K diverse latent codes from shared noise"""
    
    def __init__(
        self,
        actor_feature_dim: int = 259,
        latent_dim: int = 32,
        k_samples: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 3,
        use_single_actor: bool = True,
    ):
        """
        Args:
            actor_feature_dim: Dimension of actor features (259)
            latent_dim: Dimension of latent code (32)
            k_samples: Number of diverse samples (K=3)
            hidden_dim: Hidden dimension for SIM (64)
            num_layers: Number of layers in SIM (3)
            use_single_actor: Whether to use single-actor simplified version
        """
        super().__init__()
        
        self.actor_feature_dim = actor_feature_dim
        self.latent_dim = latent_dim
        self.k_samples = k_samples
        
        # Two SIMs: one for means (b), one for covariances (A)
        # Each outputs K * L dimensional vector per actor
        output_dim = k_samples * latent_dim
        
        if use_single_actor:
            self.mean_sim = SingleActorSIM(
                input_dim=actor_feature_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers,
            )
            
            self.cov_sim = SingleActorSIM(
                input_dim=actor_feature_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers,
            )
        else:
            self.mean_sim = SceneInteractionModule(
                input_dim=actor_feature_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers,
            )
            
            self.cov_sim = SceneInteractionModule(
                input_dim=actor_feature_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=num_layers,
            )
    
    def forward(
        self,
        actor_features: torch.Tensor,
        epsilon: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass to generate K diverse latent codes
        
        Args:
            actor_features: Actor features (N, actor_feature_dim)
            epsilon: Optional shared noise (N, latent_dim). If None, uses epsilon=0 for deterministic mode
            
        Returns:
            Tuple of:
            - latent_codes: (N, K, latent_dim) K diverse latent codes
            - mu: (N, K, latent_dim) means for each sample
            - logvar: (N, K, latent_dim) log variances for each sample
        """
        N = actor_features.shape[0]
        device = actor_features.device
        
        # Generate means and covariances
        b_output = self.mean_sim(actor_features)  # (N, K * L)
        a_output = self.cov_sim(actor_features)  # (N, K * L)
        
        # Reshape to (N, K, L)
        b = b_output.view(N, self.k_samples, self.latent_dim)  # (N, K, L)
        a = a_output.view(N, self.k_samples, self.latent_dim)  # (N, K, L)
        
        # Extract means: b_k = b[:, k, :]
        mu = b  # (N, K, L)
        
        # Extract covariances: A_k is diagonal, so we use a directly
        # For diagonal covariance: Σ_k = A_k * A_k^T = diag(a_k^2)
        # So logvar = 2 * log(|a_k|)
        # We'll use a_k^2 as variance, so logvar = 2 * log(|a_k| + eps)
        eps = 1e-8
        logvar = 2 * torch.log(torch.abs(a) + eps)  # (N, K, L)
        
        # Sample latent codes using shared noise reparameterization
        if epsilon is None:
            # Deterministic mode: use epsilon=0
            epsilon = torch.zeros(N, self.latent_dim, device=device)
        
        # Expand epsilon for all K samples: (N, L) -> (N, K, L)
        epsilon_expanded = epsilon.unsqueeze(1).expand(-1, self.k_samples, -1)  # (N, K, L)
        
        # Z_k = b_k + A_k * epsilon
        # For diagonal A_k: Z_k = b_k + a_k * epsilon
        latent_codes = mu + a * epsilon_expanded  # (N, K, L)
        
        return latent_codes, mu, logvar
    
    def sample(
        self,
        actor_features: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample K diverse latent codes
        
        Args:
            actor_features: Actor features (N, actor_feature_dim)
            deterministic: If True, uses epsilon=0 (deterministic mode)
            
        Returns:
            Tuple of (latent_codes, mu, logvar)
        """
        if deterministic:
            epsilon = None  # Will use epsilon=0
        else:
            # Sample shared noise
            N = actor_features.shape[0]
            device = actor_features.device
            epsilon = torch.randn(N, self.latent_dim, device=device)
        
        return self.forward(actor_features, epsilon)

