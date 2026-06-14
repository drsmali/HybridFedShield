"""
HybridFedShield - Hierarchical Aggregation Protocol (HAP)
Implements two-tier SMPC-inspired aggregation with
multi-Krum Byzantine filtering.

HAP operates as follows:
  Tier 1 (Regional): clients -> regional aggregator
    - Simulated SMPC: only aggregate visible, not individuals
    - multi-Krum Byzantine filtering
  Tier 2 (Global): regional aggregators -> global server
    - Weighted FedAvg across regions
"""

import numpy as np
from typing import List, Tuple, Optional
import warnings


# ─────────────────────────────────────────────
# MULTI-KRUM BYZANTINE FILTERING
# ─────────────────────────────────────────────

def multi_krum(gradients: List[List[np.ndarray]],
               f: int,
               n_select: Optional[int] = None
               ) -> List[List[np.ndarray]]:
    """
    Multi-Krum Byzantine-robust aggregation.
    Selects the n_select gradient updates whose sum of distances
    to their (n - f - 2) nearest neighbours is minimised.

    Args:
        gradients: list of gradient updates (each = list of arrays)
        f:         assumed number of Byzantine clients per region
        n_select:  number of updates to select (default = n - f)

    Returns:
        Selected subset of gradients.

    Reference: Blanchard et al. NeurIPS 2017
    """
    n = len(gradients)
    if n <= 2:
        return gradients

    f = min(f, n // 4)          # safety: at most 25%
    if n_select is None:
        n_select = max(1, n - f)
    n_select = min(n_select, n)

    # Flatten each update for distance computation
    flat = [np.concatenate([g.ravel() for g in upd])
            for upd in gradients]

    # Pairwise squared L2 distances
    dists = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.sum((flat[i] - flat[j]) ** 2)
            dists[i, j] = dists[j, i] = d

    # Score each update: sum of distances to nearest (n-f-2) neighbours
    k = max(1, n - f - 2)
    scores = np.zeros(n)
    for i in range(n):
        sorted_dists = np.sort(dists[i])
        scores[i] = sorted_dists[1:k + 1].sum()   # skip self (dist=0)

    # Select n_select updates with lowest scores
    selected_idx = np.argsort(scores)[:n_select]
    return [gradients[i] for i in selected_idx]


# ─────────────────────────────────────────────
# SIMULATED SMPC (SECURE SUMMATION SIMULATION)
# ─────────────────────────────────────────────

def smpc_aggregate(gradient_list: List[List[np.ndarray]],
                   weights: Optional[List[float]] = None
                   ) -> List[np.ndarray]:
    """
    Simulates SMPC secure summation.
    In a real deployment this uses additive secret sharing
    so the aggregator sees only the sum, never individual updates.
    In simulation: compute weighted sum directly.
    """
    if not gradient_list:
        return []

    n = len(gradient_list)
    if weights is None:
        weights = [1.0 / n] * n

    total_weight = sum(weights)
    w_norm = [w / total_weight for w in weights]

    aggregated = []
    for layer_idx in range(len(gradient_list[0])):
        layer_agg = sum(
            w * gradient_list[i][layer_idx]
            for i, w in enumerate(w_norm)
        )
        aggregated.append(layer_agg.astype(np.float32))
    return aggregated


# ─────────────────────────────────────────────
# HAP: HIERARCHICAL AGGREGATION PROTOCOL
# ─────────────────────────────────────────────

class HierarchicalAggregationProtocol:
    """
    Two-tier hierarchical FL aggregation.

    Tier 1: Within each region, apply multi-Krum filtering
            then SMPC-simulated aggregation.
    Tier 2: Across regions, apply weighted FedAvg.
    """

    def __init__(self,
                 n_clients: int,
                 n_regions: int = 3,
                 byzantine_fraction: float = 0.1):
        self.n_clients  = n_clients
        self.n_regions  = min(n_regions, n_clients)
        self.byz_frac   = byzantine_fraction
        self.assignments = self._assign_clients()
        self.round_count = 0

    def _assign_clients(self) -> List[List[int]]:
        """Assign clients to regions (geographic/org grouping)."""
        regions: List[List[int]] = [[] for _ in range(self.n_regions)]
        for cid in range(self.n_clients):
            regions[cid % self.n_regions].append(cid)
        return regions

    def aggregate(self,
                  client_updates: List[Tuple[List[np.ndarray], int]]
                  ) -> List[np.ndarray]:
        """
        Full HAP aggregation.

        Args:
            client_updates: list of (gradient_update, n_samples)
                            one per client

        Returns:
            Aggregated global gradient update.
        """
        self.round_count += 1

        # ── Tier 1: Regional aggregation ──
        regional_updates  = []
        regional_sizes    = []

        for region_clients in self.assignments:
            region_grads   = []
            region_samples = []

            for cid in region_clients:
                if cid < len(client_updates):
                    grads, n_samples = client_updates[cid]
                    region_grads.append(grads)
                    region_samples.append(n_samples)

            if not region_grads:
                continue

            # Byzantine filtering with multi-Krum
            f = max(0, int(len(region_grads) * self.byz_frac))
            filtered_grads = multi_krum(region_grads, f=f)
            filtered_sizes = region_samples[:len(filtered_grads)]

            # SMPC-simulated weighted aggregation within region
            total = sum(filtered_sizes) + 1e-8
            w     = [s / total for s in filtered_sizes]
            regional_agg  = smpc_aggregate(filtered_grads, weights=w)
            regional_updates.append(regional_agg)
            regional_sizes.append(sum(filtered_sizes))

        if not regional_updates:
            warnings.warn("HAP: No valid regional updates.")
            return client_updates[0][0] if client_updates else []

        # ── Tier 2: Global aggregation across regions ──
        total_global = sum(regional_sizes) + 1e-8
        global_weights = [s / total_global for s in regional_sizes]
        global_update  = smpc_aggregate(regional_updates,
                                        weights=global_weights)
        return global_update

    def communication_bytes(self, model_params: int,
                            bytes_per_param: int = 4) -> int:
        """
        Estimate total gradient bytes transmitted per round.
        Tier 1: n_clients × model_params × bytes_per_param (upload)
        Tier 2: n_regions  × model_params × bytes_per_param (upload)
        Plus download: n_clients × model_params × bytes_per_param
        """
        upload   = (self.n_clients + self.n_regions) * model_params * bytes_per_param
        download = self.n_clients * model_params * bytes_per_param
        return upload + download
