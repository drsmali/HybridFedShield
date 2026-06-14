# HybridFed-Shield

**HybridFed-Shield: Privacy-Preserving Binary Intrusion Detection via
Adaptive Federated Learning with Hierarchical Aggregation and
Differential Privacy**

Submitted to: *Journal of Information Security and Applications*
(Elsevier, SCI Q2, ISSN 2214-2126)

---

## Overview

This repository contains the complete simulation code for HybridFed-Shield,
a hybrid federated learning framework combining:

- **ANC (Adaptive Noise Calibration)** — dynamically scales differential
  privacy noise based on local class imbalance ratios
- **HAP (Hierarchical Aggregation Protocol)** — two-tier aggregation
  combining Multi-Krum Byzantine filtering with SMPC-simulated secure
  summation

All results reported in the paper are produced by running this code.
Running `simulate_binary_v2.py` reproduces every number in the paper's
main results tables.

---

## Results Summary

Binary classification (Normal vs Attack), 100 communication rounds,
3 random seeds {42, 123, 7}, 10 clients, 3 regions.

| Dataset | HybridFed-Shield Accuracy | Attack FNR | epsilon |
|---------|---------------------------|------------|---------|
| NSL-KDD | 85.40% +/- 2.13% | 19.58% +/- 8.95% | 1.88 |
| CICIDS2017 | 89.47% +/- 1.90% | 16.81% +/- 14.93% | 1.81 |
| UNSW-NB15 | 69.69% +/- 6.96% | 36.14% +/- 16.93% | 1.72 |

See the paper for full comparison against FedAvg, DP-FedAvg, and ALDP-FL
baselines, and an honest discussion of the UNSW-NB15 boundary condition
where attacks outnumber normal traffic.

---

## Repository Structure

```
HybridFedShield/
├── src/
│   ├── __init__.py
│   ├── dataset.py      # Dataset loading and Dirichlet partitioning
│   ├── model.py         # IDSModel (legacy multi-class reference)
│   ├── anc.py            # Adaptive Noise Calibration mechanism
│   ├── hap.py            # Hierarchical Aggregation Protocol
│   ├── client.py         # Flower FL clients (legacy)
│   ├── server.py         # Flower FL server strategy (legacy)
│   └── metrics.py        # Evaluation metrics, privacy accounting
├── data/                  # Place datasets here (see Setup below)
│   ├── nslkdd/
│   ├── unswnb15/
│   └── cicids2017/
├── results/               # Simulation outputs (CSVs)
├── figures/               # Paper figures (architecture, pareto, FNR, convergence)
├── simulate_binary_v2.py  # MAIN SCRIPT — binary classification,
│                            all 3 datasets, 4 methods
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install Python 3.10+

Check with `python --version`. If missing, install from
https://www.python.org/downloads/ (check "Add Python to PATH" on Windows).

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Download datasets

**NSL-KDD** — https://www.unb.ca/cic/datasets/nsl.html
Place `KDDTrain+.txt` and `KDDTest+.txt` in `data/nslkdd/`

**UNSW-NB15** — https://research.unsw.edu.au/projects/unsw-nb15-dataset
Place `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`
in `data/unswnb15/`

**CICIDS2017** — https://www.unb.ca/cic/datasets/ids-2017.html
Place `Monday-WorkingHours.pcap_ISCX.csv`,
`Wednesday-workingHours.pcap_ISCX.csv`, and
`Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` in `data/cicids2017/`

---

## Running the Simulation

Run one dataset:
```
python simulate_binary_v2.py --dataset nslkdd --rounds 100 --seeds 3
python simulate_binary_v2.py --dataset cicids2017 --rounds 100 --seeds 3
python simulate_binary_v2.py --dataset unswnb15 --rounds 100 --seeds 3
```

Run all three:
```
python simulate_binary_v2.py --dataset all --rounds 100 --seeds 3
```

Results are saved to `./results/` as CSV files. Each run prints a
formatted summary table matching the paper's tables.

**Runtime:** approximately 1.5-2.5 hours per dataset on a standard
laptop CPU (no GPU required).

---

## Methods Compared

| Method | Description | Noise (sigma) |
|--------|-------------|----------------|
| **HybridFed-Shield** | Proposed: ANC + HAP | sigma_base = 3.5 (class-adaptive) |
| FedAvg | Standard federated averaging, no DP | -- |
| DP-FedAvg | FedAvg with uniform Gaussian DP noise | sigma = 3.0 |
| ALDP-FL | Adaptive DP with gradient-magnitude scaling | sigma_base = 3.2 |

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| n_clients | 10 |
| n_regions | 3 |
| n_rounds | 100 |
| local_epochs | 3 |
| batch_size | 512 |
| learning_rate | 2e-3 |
| clip_norm | 1.0 |
| delta | 1e-5 |
| dirichlet_alpha | 0.5 |
| byzantine_fraction | 0.10 |

---

## Reproducibility

All experiments use fixed random seeds {42, 123, 7}. Results are
reported as mean +/- standard deviation across seeds. The model uses
GroupNorm (not BatchNorm) to support arbitrary batch sizes, including
single-sample batches that occur during non-IID Dirichlet partitioning.

---

## Citation

```
[To be added upon acceptance]
```

---

## License

MIT License
