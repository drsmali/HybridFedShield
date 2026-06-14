"""
HybridFedShield - Neural Network Model
5-layer feedforward network for intrusion detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IDSModel(nn.Module):
    """
    5-layer feedforward IDS model.
    Architecture: Input → FC(256) → BN → ReLU → Drop(0.3)
                        → FC(128) → BN → ReLU → Drop(0.3)
                        → FC(64)  → ReLU
                        → FC(n_classes, softmax)
    """

    def __init__(self, input_dim: int, n_classes: int,
                 dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_parameters(self):
        """Return parameters as list of numpy arrays (for Flower)."""
        return [p.detach().cpu().numpy()
                for p in self.parameters()]

    def set_parameters(self, parameters):
        """Set parameters from list of numpy arrays (from Flower)."""
        import numpy as np
        for p, new_val in zip(self.parameters(), parameters):
            p.data = torch.tensor(new_val, dtype=p.dtype)
