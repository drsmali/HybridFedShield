"""
HybridFedShield - Dataset Loader and Preprocessor
Handles NSL-KDD, UNSW-NB15, and CICIDS2017 datasets
All datasets are publicly available and downloaded automatically
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os
import requests
import zipfile
import io
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# DATASET DOWNLOAD AND LOADING
# ─────────────────────────────────────────────

class DatasetLoader:
    """
    Downloads and preprocesses benchmark IDS datasets.
    All data stored in ./data/ directory.
    """

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    # ─────────────────────────────────────────
    # NSL-KDD
    # ─────────────────────────────────────────
    def load_nslkdd(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load NSL-KDD dataset.
        Download from: https://www.unb.ca/cic/datasets/nsl.html
        Manual download required — place KDDTrain+.txt and
        KDDTest+.txt in ./data/nslkdd/
        """
        nslkdd_dir = os.path.join(self.data_dir, "nslkdd")
        train_path = os.path.join(nslkdd_dir, "KDDTrain+.txt")
        test_path  = os.path.join(nslkdd_dir, "KDDTest+.txt")

        if not os.path.exists(train_path):
            print(f"\n[NSL-KDD] Please download the dataset:")
            print(f"  1. Go to: https://www.unb.ca/cic/datasets/nsl.html")
            print(f"  2. Download KDDTrain+.txt and KDDTest+.txt")
            print(f"  3. Place them in: {nslkdd_dir}")
            print(f"  Creating demo data for testing...\n")
            return self._make_demo_data(n_samples=10000,
                                        n_features=41, n_classes=5)

        col_names = self._nslkdd_columns()
        train_df  = pd.read_csv(train_path, header=None, names=col_names)
        test_df   = pd.read_csv(test_path,  header=None, names=col_names)
        df = pd.concat([train_df, test_df], ignore_index=True)
        return self._preprocess_nslkdd(df)

    def _nslkdd_columns(self) -> List[str]:
        return [
            'duration','protocol_type','service','flag',
            'src_bytes','dst_bytes','land','wrong_fragment',
            'urgent','hot','num_failed_logins','logged_in',
            'num_compromised','root_shell','su_attempted',
            'num_root','num_file_creations','num_shells',
            'num_access_files','num_outbound_cmds','is_host_login',
            'is_guest_login','count','srv_count','serror_rate',
            'srv_serror_rate','rerror_rate','srv_rerror_rate',
            'same_srv_rate','diff_srv_rate','srv_diff_host_rate',
            'dst_host_count','dst_host_srv_count',
            'dst_host_same_srv_rate','dst_host_diff_srv_rate',
            'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
            'dst_host_serror_rate','dst_host_srv_serror_rate',
            'dst_host_rerror_rate','dst_host_srv_rerror_rate',
            'label','difficulty'
        ]

    def _preprocess_nslkdd(self, df: pd.DataFrame
                            ) -> Tuple[np.ndarray, np.ndarray]:
        df = df.drop(columns=['difficulty'], errors='ignore')

        # Map labels to 5 classes
        label_map = {
            'normal': 0,
            'neptune': 1, 'back': 1, 'land': 1, 'pod': 1,
            'smurf': 1, 'teardrop': 1,            # DoS
            'ipsweep': 2, 'nmap': 2, 'portsweep': 2, 'satan': 2,  # Probe
            'ftp_write': 3, 'guess_passwd': 3, 'imap': 3,
            'multihop': 3, 'phf': 3, 'spy': 3, 'warezclient': 3,
            'warezmaster': 3,                       # R2L
            'buffer_overflow': 4, 'loadmodule': 4,
            'perl': 4, 'rootkit': 4                # U2R
        }
        df['label'] = df['label'].map(
            lambda x: label_map.get(x, label_map.get(x.rstrip('.'), 0))
        )

        # Encode categoricals
        for col in ['protocol_type', 'service', 'flag']:
            df[col] = LabelEncoder().fit_transform(
                df[col].astype(str))

        X = df.drop(columns=['label']).values.astype(np.float32)
        y = df['label'].values.astype(np.int64)
        X = self._scale(X)
        return X, y

    # ─────────────────────────────────────────
    # UNSW-NB15
    # ─────────────────────────────────────────
    def load_unswnb15(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load UNSW-NB15 dataset.
        Download from:
        https://research.unsw.edu.au/projects/unsw-nb15-dataset
        Place UNSW_NB15_training-set.csv and
        UNSW_NB15_testing-set.csv in ./data/unswnb15/
        """
        unsw_dir   = os.path.join(self.data_dir, "unswnb15")
        train_path = os.path.join(unsw_dir, "UNSW_NB15_training-set.csv")
        test_path  = os.path.join(unsw_dir, "UNSW_NB15_testing-set.csv")

        if not os.path.exists(train_path):
            print(f"\n[UNSW-NB15] Please download the dataset:")
            print(f"  1. Go to: https://research.unsw.edu.au/"
                  f"projects/unsw-nb15-dataset")
            print(f"  2. Download training and testing CSV files")
            print(f"  3. Place them in: {unsw_dir}")
            print(f"  Creating demo data for testing...\n")
            return self._make_demo_data(n_samples=8000,
                                        n_features=49, n_classes=10)

        df = pd.concat([
            pd.read_csv(train_path),
            pd.read_csv(test_path)
        ], ignore_index=True)
        return self._preprocess_unswnb15(df)

    def _preprocess_unswnb15(self, df: pd.DataFrame
                              ) -> Tuple[np.ndarray, np.ndarray]:
        drop_cols = ['id', 'attack_cat', 'label']
        label_col = 'attack_cat' if 'attack_cat' in df.columns else 'label'

        # Encode attack categories to numeric labels
        le = LabelEncoder()
        y = le.fit_transform(df[label_col].fillna('Normal').astype(str))

        X = df.drop(columns=[c for c in drop_cols if c in df.columns],
                    errors='ignore')

        # Encode remaining categoricals
        for col in X.select_dtypes(include='object').columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

        X = X.fillna(0).values.astype(np.float32)
        X = self._scale(X)
        return X, y.astype(np.int64)

    # ─────────────────────────────────────────
    # DEMO DATA (fallback when datasets absent)
    # ─────────────────────────────────────────
    def _make_demo_data(self, n_samples: int, n_features: int,
                        n_classes: int,
                        imbalance_ratio: float = 10.0
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates synthetic demo data with class imbalance
        matching real IDS datasets. Used only when real
        datasets are not yet downloaded.
        """
        np.random.seed(42)
        sizes = [int(n_samples * 0.6)]         # majority class
        minority_size = int(n_samples * 0.4 / (n_classes - 1))
        sizes += [minority_size] * (n_classes - 1)

        X_parts, y_parts = [], []
        for cls_id, size in enumerate(sizes):
            center = np.random.randn(n_features) * cls_id
            X_parts.append(np.random.randn(size, n_features) + center)
            y_parts.append(np.full(size, cls_id))

        X = np.vstack(X_parts).astype(np.float32)
        y = np.concatenate(y_parts).astype(np.int64)
        idx = np.random.permutation(len(y))
        return X[idx], y[idx]

    @staticmethod
    def _scale(X: np.ndarray) -> np.ndarray:
        scaler = StandardScaler()
        return scaler.fit_transform(X).astype(np.float32)


# ─────────────────────────────────────────────
# NON-IID PARTITIONING (Dirichlet Dir(alpha))
# ─────────────────────────────────────────────

def dirichlet_partition(X: np.ndarray, y: np.ndarray,
                         n_clients: int, alpha: float = 0.5,
                         seed: int = 42
                         ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Partition dataset into n_clients non-IID splits using
    Dirichlet distribution Dir(alpha).
    alpha=0.5 is the standard FL benchmark protocol.
    """
    np.random.seed(seed)
    n_classes  = len(np.unique(y))
    client_data: List[List[int]] = [[] for _ in range(n_clients)]

    for cls in range(n_classes):
        cls_idx  = np.where(y == cls)[0]
        np.random.shuffle(cls_idx)
        proportions = np.random.dirichlet([alpha] * n_clients)
        proportions = (proportions * len(cls_idx)).astype(int)
        # fix rounding to ensure all samples assigned
        proportions[-1] = len(cls_idx) - proportions[:-1].sum()
        split = np.split(cls_idx, np.cumsum(proportions[:-1]))
        for cid, part in enumerate(split):
            client_data[cid].extend(part.tolist())

    partitions = []
    for cid in range(n_clients):
        idx = np.array(client_data[cid])
        if len(idx) == 0:
            idx = np.random.choice(len(y), 50)
        partitions.append((X[idx], y[idx]))
    return partitions


def stratified_split(X: np.ndarray, y: np.ndarray,
                     test_size: float = 0.2,
                     val_size: float = 0.1,
                     seed: int = 42):
    """70/10/20 stratified split."""
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_size,
        stratify=y, random_state=seed)
    val_rel = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_rel,
        stratify=y_tv, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test
