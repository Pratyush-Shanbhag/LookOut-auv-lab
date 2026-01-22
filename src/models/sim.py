"""Scene Interaction Module (SIM) for GNN-based motion forecasting"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SceneInteractionModule(nn.Module):
    """Scene Interaction Module (SIM) - GNN for actor interaction modeling"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
    ):
        """
        Args:
            input_dim: Input feature dimension per actor
            hidden_dim: Hidden state dimension
            output_dim: Output dimension per actor
            num_layers: Number of message passing layers
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Edge MLP (3-layer) for computing edge activations
        # Input: [h_i, h_j, distance] -> activation
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # GRU cell for updating node states
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        
        # Output MLP (2-layer)
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def compute_distance(self, boxes_i: torch.Tensor, boxes_j: torch.Tensor) -> torch.Tensor:
        """
        Compute projected distance between two bounding boxes
        
        Args:
            boxes_i: (N, 5) boxes [x, y, w, h, angle]
            boxes_j: (M, 5) boxes [x, y, w, h, angle]
            
        Returns:
            Distances (N, M)
        """
        # For single vessel scenario, distance is not needed
        # But we'll compute Euclidean distance between centers
        centers_i = boxes_i[:, :2]  # (N, 2)
        centers_j = boxes_j[:, :2]  # (M, 2)
        
        # Compute pairwise distances
        diff = centers_i.unsqueeze(1) - centers_j.unsqueeze(0)  # (N, M, 2)
        distances = torch.norm(diff, dim=2)  # (N, M)
        
        return distances
    
    def forward(
        self,
        actor_features: torch.Tensor,
        boxes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through SIM
        
        Args:
            actor_features: Actor features (N, input_dim) where N is number of actors
            boxes: Optional bounding boxes (N, 5) for distance computation
            
        Returns:
            Output features (N, output_dim)
        """
        N = actor_features.shape[0]
        device = actor_features.device
        
        # Project input features
        h = self.input_proj(actor_features)  # (N, hidden_dim)
        
        # For single vessel scenario, no edges needed
        # But we'll implement the general case for future multi-vessel support
        
        # Message passing layers
        for layer in range(self.num_layers):
            # Compute edge activations
            if boxes is not None and N > 1:
                # Compute distances
                distances = self.compute_distance(boxes, boxes)  # (N, N)
                
                # Create edge features: [h_i, h_j, distance]
                h_i = h.unsqueeze(1).expand(-1, N, -1)  # (N, N, hidden_dim)
                h_j = h.unsqueeze(0).expand(N, -1, -1)  # (N, N, hidden_dim)
                distances_expanded = distances.unsqueeze(2)  # (N, N, 1)
                
                edge_features = torch.cat([h_i, h_j, distances_expanded], dim=2)  # (N, N, 2*hidden_dim+1)
                
                # Compute edge activations
                edge_activations = self.edge_mlp(edge_features)  # (N, N, hidden_dim)
                
                # Feature-wise max pooling over neighbors
                messages = edge_activations.max(dim=1)[0]  # (N, hidden_dim)
            else:
                # Single actor or no boxes - use self-connection
                messages = h
            
            # Update node states with GRU
            h_new = self.gru(messages, h)  # (N, hidden_dim)
            h = h_new
        
        # Apply output MLP
        output = self.output_mlp(h)  # (N, output_dim)
        
        return output


class SingleActorSIM(nn.Module):
    """Simplified SIM for single actor scenario (no graph needed)"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
    ):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            num_layers: Number of MLP layers
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Build MLP layers
        for i in range(num_layers - 1):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, actor_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            actor_features: Actor features (N, input_dim)
            
        Returns:
            Output features (N, output_dim)
        """
        return self.mlp(actor_features)

