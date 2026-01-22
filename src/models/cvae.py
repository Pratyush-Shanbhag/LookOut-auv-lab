"""CVAE for trajectory prediction"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

from .sim import SceneInteractionModule, SingleActorSIM


class CVAEEncoder(nn.Module):
    """CVAE Encoder q_φ(Z|X, Y)"""
    
    def __init__(
        self,
        actor_feature_dim: int = 259,
        trajectory_dim: int = 20,  # 10 waypoints × 2D
        latent_dim: int = 32,
        hidden_dim: int = 256,
        num_layers: int = 3,
        use_single_actor: bool = True,
    ):
        """
        Args:
            actor_feature_dim: Dimension of actor features (259)
            trajectory_dim: Dimension of trajectory (20)
            latent_dim: Dimension of latent code (32)
            hidden_dim: Hidden dimension for SIM (256)
            num_layers: Number of layers in SIM (3)
            use_single_actor: Whether to use single-actor simplified version
        """
        super().__init__()
        
        self.actor_feature_dim = actor_feature_dim
        self.trajectory_dim = trajectory_dim
        self.latent_dim = latent_dim
        
        # Concatenate actor features and trajectory
        input_dim = actor_feature_dim + trajectory_dim
        
        if use_single_actor:
            self.sim = SingleActorSIM(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                num_layers=num_layers,
            )
        else:
            self.sim = SceneInteractionModule(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                num_layers=num_layers,
            )
        
        # Output heads for μ and logvar
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
    
    def forward(
        self,
        actor_features: torch.Tensor,
        trajectory: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            actor_features: Actor features (N, actor_feature_dim)
            trajectory: Ground truth trajectory (N, trajectory_dim)
            
        Returns:
            Tuple of (μ, logvar) both (N, latent_dim)
        """
        # Concatenate actor features and trajectory
        x = torch.cat([actor_features, trajectory], dim=1)  # (N, actor_feature_dim + trajectory_dim)
        
        # Process through SIM
        h = self.sim(x)  # (N, hidden_dim)
        
        # Compute μ and logvar
        mu = self.mu_head(h)  # (N, latent_dim)
        logvar = self.logvar_head(h)  # (N, latent_dim)
        
        return mu, logvar
    
    def sample(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Sample latent code using reparameterization trick
        
        Args:
            mu: Mean (N, latent_dim)
            logvar: Log variance (N, latent_dim)
            
        Returns:
            Sampled latent code (N, latent_dim)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z


class CVAEDecoder(nn.Module):
    """CVAE Decoder f_θ(X, Z)"""
    
    def __init__(
        self,
        actor_feature_dim: int = 259,
        latent_dim: int = 32,
        trajectory_dim: int = 20,  # 10 waypoints × 2D
        hidden_dim: int = 256,
        num_layers: int = 4,
        use_single_actor: bool = True,
    ):
        """
        Args:
            actor_feature_dim: Dimension of actor features (259)
            latent_dim: Dimension of latent code (32)
            trajectory_dim: Dimension of output trajectory (20)
            hidden_dim: Hidden dimension for SIM (256)
            num_layers: Number of layers in SIM (4)
            use_single_actor: Whether to use single-actor simplified version
        """
        super().__init__()
        
        self.actor_feature_dim = actor_feature_dim
        self.latent_dim = latent_dim
        self.trajectory_dim = trajectory_dim
        
        # Concatenate actor features and latent code
        input_dim = actor_feature_dim + latent_dim
        
        if use_single_actor:
            self.sim = SingleActorSIM(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=trajectory_dim,
                num_layers=num_layers,
            )
        else:
            self.sim = SceneInteractionModule(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=trajectory_dim,
                num_layers=num_layers,
            )
    
    def forward(
        self,
        actor_features: torch.Tensor,
        latent_code: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            actor_features: Actor features (N, actor_feature_dim)
            latent_code: Latent code (N, latent_dim)
            
        Returns:
            Predicted trajectory (N, trajectory_dim)
        """
        # Concatenate actor features and latent code
        x = torch.cat([actor_features, latent_code], dim=1)  # (N, actor_feature_dim + latent_dim)
        
        # Process through SIM
        trajectory = self.sim(x)  # (N, trajectory_dim)
        
        return trajectory


class CVAE(nn.Module):
    """Complete CVAE model for trajectory prediction"""
    
    def __init__(
        self,
        actor_feature_dim: int = 259,
        trajectory_dim: int = 20,
        latent_dim: int = 32,
        encoder_hidden_dim: int = 256,
        encoder_layers: int = 3,
        decoder_hidden_dim: int = 256,
        decoder_layers: int = 4,
        use_single_actor: bool = True,
    ):
        """
        Args:
            actor_feature_dim: Dimension of actor features (259)
            trajectory_dim: Dimension of trajectory (20)
            latent_dim: Dimension of latent code (32)
            encoder_hidden_dim: Hidden dimension for encoder SIM
            encoder_layers: Number of layers in encoder SIM
            decoder_hidden_dim: Hidden dimension for decoder SIM
            decoder_layers: Number of layers in decoder SIM
            use_single_actor: Whether to use single-actor simplified version
        """
        super().__init__()
        
        self.encoder = CVAEEncoder(
            actor_feature_dim=actor_feature_dim,
            trajectory_dim=trajectory_dim,
            latent_dim=latent_dim,
            hidden_dim=encoder_hidden_dim,
            num_layers=encoder_layers,
            use_single_actor=use_single_actor,
        )
        
        self.decoder = CVAEDecoder(
            actor_feature_dim=actor_feature_dim,
            latent_dim=latent_dim,
            trajectory_dim=trajectory_dim,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_layers,
            use_single_actor=use_single_actor,
        )
    
    def forward(
        self,
        actor_features: torch.Tensor,
        trajectory: Optional[torch.Tensor] = None,
        sample_latent: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            actor_features: Actor features (N, actor_feature_dim)
            trajectory: Ground truth trajectory (N, trajectory_dim) for training
            sample_latent: Whether to sample latent (True) or use prior (False)
            
        Returns:
            Tuple of (predicted_trajectory, mu, logvar)
        """
        if trajectory is not None:
            # Training: use encoder to get posterior
            mu, logvar = self.encoder(actor_features, trajectory)
            if sample_latent:
                z = self.encoder.sample(mu, logvar)
            else:
                z = mu
        else:
            # Inference: sample from prior N(0, I)
            N = actor_features.shape[0]
            device = actor_features.device
            z = torch.randn(N, self.encoder.latent_dim, device=device)
            mu = torch.zeros_like(z)
            logvar = torch.zeros_like(z)
        
        # Decode
        pred_trajectory = self.decoder(actor_features, z)
        
        return pred_trajectory, mu, logvar

