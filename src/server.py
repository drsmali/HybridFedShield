"""
HybridFedShield - Flower Server Strategy
Implements HAP-based server-side aggregation strategy.
"""

import flwr as fl
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from flwr.common import (
    Parameters, Scalar, FitRes, EvaluateRes,
    parameters_to_ndarrays, ndarrays_to_parameters
)
from flwr.server.client_proxy import ClientProxy
from src.hap import HierarchicalAggregationProtocol


class HybridFedShieldStrategy(fl.server.strategy.Strategy):
    """
    Custom Flower strategy implementing HAP aggregation.
    Wraps multi-Krum Byzantine filtering + two-tier aggregation.
    """

    def __init__(self,
                 initial_parameters: Parameters,
                 n_clients: int,
                 n_regions: int = 3,
                 byzantine_fraction: float = 0.10,
                 min_fit_clients: int = 2,
                 min_evaluate_clients: int = 2,
                 min_available_clients: int = 2):

        super().__init__()
        self.initial_parameters    = initial_parameters
        self.hap                   = HierarchicalAggregationProtocol(
            n_clients, n_regions, byzantine_fraction)
        self.min_fit_clients       = min_fit_clients
        self.min_evaluate_clients  = min_evaluate_clients
        self.min_available_clients = min_available_clients

        # Round-level tracking
        self.round_metrics: List[Dict] = []

    def initialize_parameters(
            self, client_manager) -> Optional[Parameters]:
        return self.initial_parameters

    def configure_fit(self, server_round, parameters,
                      client_manager):
        config = {"server_round": server_round}
        sample_size = max(self.min_fit_clients,
                          client_manager.num_available())
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_fit_clients)
        return [(c, fl.common.FitIns(parameters, config))
                for c in clients]

    def aggregate_fit(
            self,
            server_round: int,
            results: List[Tuple[ClientProxy, FitRes]],
            failures):

        if not results:
            return None, {}

        # Extract updates and sample sizes
        client_updates = []
        for _, fit_res in results:
            params   = parameters_to_ndarrays(fit_res.parameters)
            n_samples = fit_res.num_examples
            client_updates.append((params, n_samples))

        # HAP aggregation (multi-Krum + two-tier SMPC)
        aggregated = self.hap.aggregate(client_updates)

        # Collect sigma values for privacy accounting
        sigmas = []
        for _, fit_res in results:
            if "sigma_i" in fit_res.metrics:
                sigmas.append(fit_res.metrics["sigma_i"])

        metrics = {
            "round": server_round,
            "n_clients": len(results),
            "mean_sigma": float(np.mean(sigmas)) if sigmas else 1.0,
        }
        self.round_metrics.append(metrics)

        return ndarrays_to_parameters(aggregated), metrics

    def configure_evaluate(self, server_round, parameters,
                            client_manager):
        config = {"server_round": server_round}
        sample_size = max(self.min_evaluate_clients,
                          client_manager.num_available())
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_evaluate_clients)
        return [(c, fl.common.EvaluateIns(parameters, config))
                for c in clients]

    def aggregate_evaluate(
            self,
            server_round: int,
            results: List[Tuple[ClientProxy, EvaluateRes]],
            failures):

        if not results:
            return None, {}

        total_examples = sum(r.num_examples for _, r in results)
        weighted_acc = sum(
            r.metrics.get("accuracy", 0) * r.num_examples
            for _, r in results
        ) / (total_examples + 1e-8)

        return (sum(r.loss * r.num_examples
                    for _, r in results) / (total_examples + 1e-8),
                {"accuracy": weighted_acc})

    def evaluate(self, server_round, parameters):
        return None


class FedAvgDPStrategy(fl.server.strategy.FedAvg):
    """Standard FedAvg strategy (baseline)."""
    pass
