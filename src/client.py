"""
HybridFedShield - Flower FL Client
Implements local training with ANC differential privacy.
"""

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Tuple, Optional
from src.model import IDSModel
from src.anc   import AdaptiveNoiseCalibration


class HybridFedShieldClient(fl.client.NumPyClient):
    """
    Flower client for HybridFedShield.
    Performs local training with ANC-calibrated DP noise.
    """

    def __init__(self,
                 client_id: int,
                 X_train: np.ndarray,
                 y_train: np.ndarray,
                 X_val:   np.ndarray,
                 y_val:   np.ndarray,
                 input_dim: int,
                 n_classes: int,
                 anc: AdaptiveNoiseCalibration,
                 batch_size: int = 256,
                 local_epochs: int = 3,
                 lr: float = 1e-3,
                 device: str = "cpu"):

        self.client_id    = client_id
        self.X_train      = torch.tensor(X_train, dtype=torch.float32)
        self.y_train      = torch.tensor(y_train, dtype=torch.long)
        self.X_val        = torch.tensor(X_val,   dtype=torch.float32)
        self.y_val        = torch.tensor(y_val,   dtype=torch.long)
        self.input_dim    = input_dim
        self.n_classes    = n_classes
        self.anc          = anc
        self.batch_size   = batch_size
        self.local_epochs = local_epochs
        self.lr           = lr
        self.device       = torch.device(device)

        # Compute imbalance ratio once
        self.rho_i = anc.compute_rho(y_train)

        self.model = IDSModel(input_dim, n_classes).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

    # ──────────────────────────────────────
    # Flower interface
    # ──────────────────────────────────────

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return self.model.get_parameters()

    def set_parameters(self, parameters: List[np.ndarray]):
        self.model.set_parameters(parameters)

    def fit(self, parameters: List[np.ndarray],
            config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """Local training with ANC-calibrated DP noise."""
        self.set_parameters(parameters)

        # Store initial params for gradient computation
        init_params = [p.detach().cpu().numpy().copy()
                       for p in self.model.parameters()]

        # ── Local SGD ──
        self.model.train()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr,
            weight_decay=1e-5)
        loader = DataLoader(
            TensorDataset(self.X_train, self.y_train),
            batch_size=self.batch_size, shuffle=True)

        for _ in range(self.local_epochs):
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad()
                loss = self.criterion(
                    self.model(X_batch), y_batch)
                loss.backward()
                optimizer.step()

        # ── Compute pseudo-gradients (param delta) ──
        new_params = [p.detach().cpu().numpy()
                      for p in self.model.parameters()]
        grad_delta = [new_params[i] - init_params[i]
                      for i in range(len(new_params))]

        # ── Estimate gradient sensitivity ──
        delta_i = self.anc.compute_delta_i(grad_delta)

        # ── Apply ANC noise ──
        noised_delta, sigma_i = self.anc.clip_and_noise(
            grad_delta, self.rho_i, delta_i,
            seed=self.client_id)

        # Apply noised delta to initial params
        noised_params = [
            init_params[i] + noised_delta[i]
            for i in range(len(init_params))
        ]

        metrics = {
            "rho_i":    float(self.rho_i),
            "sigma_i":  float(sigma_i),
            "delta_i":  float(delta_i),
            "n_train":  len(self.y_train),
        }
        return noised_params, len(self.y_train), metrics

    def evaluate(self, parameters: List[np.ndarray],
                 config: Dict) -> Tuple[float, int, Dict]:
        """Evaluate on local validation set."""
        self.set_parameters(parameters)
        self.model.eval()

        loader = DataLoader(
            TensorDataset(self.X_val, self.y_val),
            batch_size=512, shuffle=False)

        total_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                logits  = self.model(X_batch)
                loss    = self.criterion(logits, y_batch)
                preds   = logits.argmax(dim=1)

                total_loss += loss.item() * len(y_batch)
                correct    += (preds == y_batch).sum().item()
                total      += len(y_batch)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(y_batch.cpu().numpy().tolist())

        accuracy = correct / (total + 1e-8)
        avg_loss = total_loss / (total + 1e-8)

        return float(avg_loss), total, {"accuracy": float(accuracy)}


# ──────────────────────────────────────
# BASELINE CLIENT (Standard FedAvg, no DP)
# ──────────────────────────────────────

class FedAvgClient(fl.client.NumPyClient):
    """Standard FedAvg client — no differential privacy."""

    def __init__(self, client_id, X_train, y_train,
                 X_val, y_val, input_dim, n_classes,
                 batch_size=256, local_epochs=3,
                 lr=1e-3, device="cpu"):
        self.X_train      = torch.tensor(X_train, dtype=torch.float32)
        self.y_train      = torch.tensor(y_train, dtype=torch.long)
        self.X_val        = torch.tensor(X_val,   dtype=torch.float32)
        self.y_val        = torch.tensor(y_val,   dtype=torch.long)
        self.batch_size   = batch_size
        self.local_epochs = local_epochs
        self.lr           = lr
        self.device       = torch.device(device)
        self.model        = IDSModel(input_dim, n_classes).to(self.device)
        self.criterion    = nn.CrossEntropyLoss()

    def get_parameters(self, config):
        return self.model.get_parameters()

    def set_parameters(self, parameters):
        self.model.set_parameters(parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        loader = DataLoader(
            TensorDataset(self.X_train, self.y_train),
            batch_size=self.batch_size, shuffle=True)
        for _ in range(self.local_epochs):
            for X_b, y_b in loader:
                X_b = X_b.to(self.device)
                y_b = y_b.to(self.device)
                optimizer.zero_grad()
                self.criterion(self.model(X_b), y_b).backward()
                optimizer.step()
        return self.model.get_parameters(), len(self.y_train), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        loader = DataLoader(
            TensorDataset(self.X_val, self.y_val),
            batch_size=512, shuffle=False)
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b = X_b.to(self.device)
                y_b = y_b.to(self.device)
                logits = self.model(X_b)
                loss   = self.criterion(logits, y_b)
                preds  = logits.argmax(1)
                total_loss += loss.item() * len(y_b)
                correct    += (preds == y_b).sum().item()
                total      += len(y_b)
        return (total_loss/(total+1e-8), total,
                {"accuracy": correct/(total+1e-8)})
