"""
HybridFedShield - Adaptive Noise Calibration (ANC)
Implements per-client class-imbalance-aware DP noise scaling.

Key formula (Equation 6 in paper):
  sigma_i = sigma_base * phi(rho_i, Delta_i)
  phi(rho_i, Delta_i) = exp(-lambda * (1 - rho_i))
                        * (1 + mu * Delta_i / Delta_max)

Where:
  rho_i     = class imbalance ratio at client i
              = n_minority / n_total
  Delta_i   = gradient sensitivity estimate at client i
  sigma_base = base noise multiplier
  lambda, mu = hyperparameters (default 2.0, 0.5)
"""

import numpy as np
import torch
from typing import List, Tuple, Optional
import math


class AdaptiveNoiseCalibration:
    """
    ANC: Adapts differential privacy noise scale
    to per-client class imbalance ratio and gradient sensitivity.
    Formally proven to preserve global (epsilon, delta)-DP
    via parallel composition (Theorem 1 in paper).
    """

    def __init__(self,
                 sigma_base: float = 1.0,
                 lambda_: float = 2.0,
                 mu: float = 0.5,
                 clip_norm: float = 1.0):
        self.sigma_base  = sigma_base
        self.lambda_     = lambda_
        self.mu          = mu
        self.clip_norm   = clip_norm
        self.delta_max   = 1.0   # updated after first round

    def compute_rho(self, labels: np.ndarray) -> float:
        """
        Compute minority-class imbalance ratio.
        rho = n_minority / n_total
        where n_minority = count of rarest class
        """
        if len(labels) == 0:
            return 0.5
        _, counts = np.unique(labels, return_counts=True)
        n_minority = counts.min()
        n_total    = len(labels)
        return float(n_minority) / float(n_total)

    def compute_delta_i(self, gradients: List[np.ndarray]) -> float:
        """
        Estimate gradient sensitivity as mean L2 norm
        of per-parameter gradients.
        """
        if not gradients:
            return 1.0
        norms = [np.linalg.norm(g) for g in gradients if g is not None]
        return float(np.mean(norms)) if norms else 1.0

    def phi(self, rho_i: float, delta_i: float) -> float:
        """
        Noise scale multiplier function.
        Bounded: phi_min = exp(-lambda) > 0 (prevents privacy collapse)
        """
        imbalance_term   = math.exp(-self.lambda_ * (1.0 - rho_i))
        sensitivity_term = 1.0 + self.mu * (delta_i / max(self.delta_max, 1e-8))
        return imbalance_term * sensitivity_term

    def sigma_min(self) -> float:
        """
        Lower bound on noise scale.
        sigma_min = sigma_base * exp(-lambda) > 0
        Corollary 1 in paper.
        """
        return self.sigma_base * math.exp(-self.lambda_)

    def compute_sigma_i(self, rho_i: float, delta_i: float) -> float:
        """Compute client-specific noise scale."""
        phi_val  = self.phi(rho_i, delta_i)
        sigma_i  = self.sigma_base * phi_val
        # Ensure sigma >= sigma_min (Corollary 1)
        return max(sigma_i, self.sigma_min())

    def clip_and_noise(self,
                       gradients: List[np.ndarray],
                       rho_i: float,
                       delta_i: float,
                       seed: Optional[int] = None
                       ) -> Tuple[List[np.ndarray], float]:
        """
        Apply gradient clipping + ANC-calibrated Gaussian noise.
        Returns noised gradients and the sigma_i used.
        """
        if seed is not None:
            np.random.seed(seed)

        sigma_i = self.compute_sigma_i(rho_i, delta_i)

        noised = []
        for g in gradients:
            # Clip to L2 norm bound C
            norm  = np.linalg.norm(g)
            scale = min(1.0, self.clip_norm / (norm + 1e-8))
            g_clip = g * scale

            # Add calibrated Gaussian noise
            noise  = np.random.normal(
                0, sigma_i * self.clip_norm, size=g.shape)
            noised.append((g_clip + noise).astype(np.float32))

        return noised, sigma_i

    def epsilon_per_round(self, sigma_i: float, delta: float = 1e-5) -> float:
        """
        Per-round privacy cost for a single client.
        Using standard Gaussian mechanism analysis:
        epsilon_i <= C * sqrt(2 * ln(1.25/delta)) / sigma_i
        """
        if sigma_i <= 0:
            return float('inf')
        return (self.clip_norm *
                math.sqrt(2.0 * math.log(1.25 / delta)) / sigma_i)

    def update_delta_max(self, delta_values: List[float]):
        """Update global sensitivity estimate across clients."""
        if delta_values:
            self.delta_max = max(delta_values)
