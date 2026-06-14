"""
HybridFedShield - Evaluation Metrics
Computes accuracy, macro F1, minority-class FNR,
and privacy budget tracking.
"""

import numpy as np
import math
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report
)
from scipy import stats


# ─────────────────────────────────────────────
# CLASSIFICATION METRICS
# ─────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray,
                    y_pred: np.ndarray,
                    minority_threshold: float = 0.10
                    ) -> Dict[str, float]:
    """
    Compute all metrics reported in the paper.

    Returns:
        accuracy:       overall accuracy
        macro_f1:       macro-averaged F1 score
        minority_fnr:   mean FNR over minority classes
                        (classes in bottom minority_threshold by frequency)
        weighted_f1:    weighted F1 score
    """
    accuracy  = accuracy_score(y_true, y_pred)
    macro_f1  = f1_score(y_true, y_pred, average='macro',
                         zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted',
                            zero_division=0)

    # ── Minority FNR ──
    minority_fnr = compute_minority_fnr(
        y_true, y_pred, threshold=minority_threshold)

    return {
        "accuracy":     float(accuracy),
        "macro_f1":     float(macro_f1),
        "weighted_f1":  float(weighted_f1),
        "minority_fnr": float(minority_fnr),
    }


def compute_minority_fnr(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          threshold: float = 0.10) -> float:
    """
    Mean FNR over minority classes.
    Minority classes = those in the bottom `threshold` fraction
    by sample count.
    """
    classes, counts = np.unique(y_true, return_counts=True)
    total = len(y_true)

    # Identify minority classes (bottom threshold fraction)
    freq = counts / total
    sorted_idx = np.argsort(freq)
    cumulative  = 0.0
    minority_classes = []
    for idx in sorted_idx:
        cumulative += freq[idx]
        minority_classes.append(classes[idx])
        if cumulative >= threshold:
            break

    if not minority_classes:
        return 0.0

    fnr_list = []
    cm = confusion_matrix(y_true, y_pred,
                          labels=list(classes))
    for i, cls in enumerate(classes):
        if cls in minority_classes:
            tp  = cm[i, i]
            fn  = cm[i].sum() - tp
            fnr = fn / (tp + fn + 1e-8)
            fnr_list.append(fnr)

    return float(np.mean(fnr_list)) if fnr_list else 0.0


# ─────────────────────────────────────────────
# PRIVACY BUDGET TRACKING (RDP accountant)
# ─────────────────────────────────────────────

class PrivacyAccountant:
    """
    Tracks cumulative (epsilon, delta)-DP expenditure
    using the Rényi Differential Privacy (RDP) accountant.
    Reference: Mironov I. IEEE CSF 2017
    """

    def __init__(self,
                 delta: float = 1e-5,
                 alpha: int = 8):
        self.delta     = delta
        self.alpha     = alpha              # RDP order
        self.rdp_total = 0.0               # cumulative RDP

    def accumulate(self, sigma: float,
                   q: float,
                   steps: int = 1):
        """
        Add RDP for `steps` rounds of DP-SGD with
        noise multiplier sigma and sampling rate q.

        RDP at order alpha for Gaussian mechanism:
          epsilon_RDP(alpha) = alpha * q^2 / (2 * sigma^2)
        (approximate, valid for large sigma)
        """
        rdp_per_step = self.alpha * (q ** 2) / (2.0 * sigma ** 2)
        self.rdp_total += rdp_per_step * steps

    def get_epsilon(self) -> float:
        """
        Convert RDP to (epsilon, delta)-DP.
        epsilon = rdp_total + log(1/delta)/(alpha-1)
        """
        if self.alpha <= 1:
            return float('inf')
        eps = (self.rdp_total
               + math.log(1.0 / self.delta) / (self.alpha - 1))
        return float(eps)

    def reset(self):
        self.rdp_total = 0.0


# ─────────────────────────────────────────────
# STATISTICAL SIGNIFICANCE TESTING
# ─────────────────────────────────────────────

def paired_ttest(scores_a: List[float],
                 scores_b: List[float]) -> Tuple[float, float]:
    """
    Paired t-test between two sets of per-seed scores.
    Returns (t_stat, p_value).
    """
    if len(scores_a) < 2 or len(scores_a) != len(scores_b):
        return 0.0, 1.0
    t_stat, p_val = stats.ttest_rel(scores_a, scores_b)
    return float(t_stat), float(p_val)


# ─────────────────────────────────────────────
# COMMUNICATION OVERHEAD
# ─────────────────────────────────────────────

def compute_communication_gb(n_clients: int,
                              n_regions: int,
                              n_params: int,
                              n_rounds: int,
                              bytes_per_param: int = 4) -> float:
    """
    Total gradient bytes transmitted in GB across all rounds.
    Upload: (n_clients + n_regions) * n_params * bytes * n_rounds
    Download: n_clients * n_params * bytes * n_rounds
    """
    upload_bytes   = (n_clients + n_regions) * n_params * bytes_per_param
    download_bytes = n_clients * n_params * bytes_per_param
    total_bytes    = (upload_bytes + download_bytes) * n_rounds
    return total_bytes / (1024 ** 3)    # convert to GB


def count_parameters(model) -> int:
    """Count total trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad)
