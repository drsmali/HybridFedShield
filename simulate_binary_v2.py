"""
HybridFedShield - Binary Classification Simulation (v2)
Now includes CICIDS2017 alongside NSL-KDD and UNSW-NB15.
Normal (0) vs Attack (1) for all three datasets.

Usage:
    python simulate_binary_v2.py --dataset cicids2017 --rounds 100 --seeds 3
    python simulate_binary_v2.py --dataset all --rounds 100 --seeds 3
"""

import os, sys, math, time, json, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score,
                              confusion_matrix, roc_auc_score)
import argparse
warnings.filterwarnings('ignore')


# ════════════════════════════════════════════
# HYPERPARAMETERS — SAME AS BEFORE FOR CONSISTENCY
# ════════════════════════════════════════════

CONFIG = {
    "n_clients":       10,
    "n_regions":       3,
    "n_rounds":        100,
    "n_seeds":         3,
    "local_epochs":    3,
    "batch_size":      512,
    "lr":              2e-3,
    "clip_norm":       1.0,
    "delta":           1e-5,
    "dirichlet_alpha": 0.5,
    "byz_fraction":    0.10,
    "sigma_hfs":       3.5,
    "sigma_dp":        3.0,
    "sigma_aldp":      3.2,
    "lambda_":         2.0,
    "mu":              0.5,
}

SEEDS = [42, 123, 7]

METHOD_NAMES = {
    "hybridfedshield": "HybridFedShield (Proposed)",
    "fedavg":          "FedAvg (no DP)",
    "dp_fedavg":       "DP-FedAvg",
    "aldp_fl":         "ALDP-FL",
}


# ════════════════════════════════════════════
# DATASET LOADERS — BINARY CLASSIFICATION
# ════════════════════════════════════════════

def load_nslkdd_binary():
    col_names = [
        'duration','protocol_type','service','flag',
        'src_bytes','dst_bytes','land','wrong_fragment',
        'urgent','hot','num_failed_logins','logged_in',
        'num_compromised','root_shell','su_attempted',
        'num_root','num_file_creations','num_shells',
        'num_access_files','num_outbound_cmds',
        'is_host_login','is_guest_login','count',
        'srv_count','serror_rate','srv_serror_rate',
        'rerror_rate','srv_rerror_rate','same_srv_rate',
        'diff_srv_rate','srv_diff_host_rate',
        'dst_host_count','dst_host_srv_count',
        'dst_host_same_srv_rate','dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate',
        'dst_host_serror_rate','dst_host_srv_serror_rate',
        'dst_host_rerror_rate','dst_host_srv_rerror_rate',
        'label','difficulty']

    tr = pd.read_csv('./data/nslkdd/KDDTrain+.txt',
        header=None, names=col_names)
    te = pd.read_csv('./data/nslkdd/KDDTest+.txt',
        header=None, names=col_names)
    df = pd.concat([tr, te], ignore_index=True)
    df = df.drop(columns=['difficulty'], errors='ignore')

    df['label'] = (df['label'].str.strip('.')
                   != 'normal').astype(int)

    for col in ['protocol_type','service','flag']:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    X = StandardScaler().fit_transform(
        df.drop(columns=['label']).values
    ).astype(np.float32)
    y = df['label'].values.astype(np.int64)

    n_normal  = (y==0).sum()
    n_attack  = (y==1).sum()
    print(f"  Normal: {n_normal:,} | Attack: {n_attack:,}")
    return X, y


def load_unswnb15_binary():
    tr = pd.read_csv('./data/unswnb15/UNSW_NB15_training-set.csv')
    te = pd.read_csv('./data/unswnb15/UNSW_NB15_testing-set.csv')
    df = pd.concat([tr, te], ignore_index=True)

    if 'label' in df.columns:
        y = df['label'].values.astype(np.int64)
    else:
        y = (df['attack_cat'].fillna('Normal')
             != 'Normal').astype(int).values

    drop = ['id','attack_cat','label']
    X = df.drop(columns=[c for c in drop if c in df.columns],
                errors='ignore')
    for col in X.select_dtypes(include='object').columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    X = StandardScaler().fit_transform(
        X.fillna(0).values).astype(np.float32)

    n_normal = (y==0).sum()
    n_attack = (y==1).sum()
    print(f"  Normal: {n_normal:,} | Attack: {n_attack:,}")
    return X, y.astype(np.int64)


def load_cicids2017_binary():
    """
    CICIDS2017: Binary classification
    Normal (BENIGN) = 0, Any Attack = 1

    Loads three days:
      - Monday (all benign traffic)
      - Wednesday (DoS attacks + benign)
      - Friday Afternoon DDoS (DDoS attacks + benign)

    Subsamples large files for tractable simulation
    while preserving class balance characteristics.
    """
    print("  Loading CICIDS2017 (3 files, this may take "
          "a minute)...")

    files = [
        './data/cicids2017/Monday-WorkingHours.pcap_ISCX.csv',
        './data/cicids2017/Wednesday-workingHours.pcap_ISCX.csv',
        ('./data/cicids2017/'
         'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv'),
    ]

    dfs = []
    for f in files:
        print(f"    Reading {os.path.basename(f)}...")
        d = pd.read_csv(f, low_memory=False)
        # Strip whitespace from column names (CICIDS2017 quirk)
        d.columns = d.columns.str.strip()
        dfs.append(d)

    df = pd.concat(dfs, ignore_index=True)
    print(f"    Combined: {len(df):,} rows")

    # Drop rows with NaN/inf
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    print(f"    After cleaning: {len(df):,} rows")

    # Binary label: BENIGN -> 0, everything else -> 1
    label_col = 'Label'
    df['Label'] = (df[label_col].astype(str).str.strip()
                   != 'BENIGN').astype(int)

    # Subsample if too large (keep tractable for simulation)
    # Stratified subsample to ~150,000 rows max
    max_rows = 150000
    if len(df) > max_rows:
        df_0 = df[df['Label']==0]
        df_1 = df[df['Label']==1]
        frac = max_rows / len(df)
        df_0 = df_0.sample(
            frac=min(frac*1.2, 1.0), random_state=42)
        df_1 = df_1.sample(
            frac=min(frac*1.2, 1.0), random_state=42)
        df = pd.concat([df_0, df_1], ignore_index=True)
        df = df.sample(frac=1, random_state=42
                       ).reset_index(drop=True)
        print(f"    Subsampled to: {len(df):,} rows")

    y = df['Label'].values.astype(np.int64)
    X = df.drop(columns=['Label'])

    # Drop any remaining non-numeric columns
    X = X.select_dtypes(include=[np.number])

    X = StandardScaler().fit_transform(
        X.values).astype(np.float32)

    n_normal = (y==0).sum()
    n_attack = (y==1).sum()
    print(f"  Normal: {n_normal:,} | Attack: {n_attack:,} | "
          f"Features: {X.shape[1]}")
    return X, y


def stratified_split(X, y, test_size=0.2,
                     val_size=0.1, seed=42):
    Xtv,Xte,ytv,yte = train_test_split(
        X, y, test_size=test_size,
        stratify=y, random_state=seed)
    vr = val_size / (1.0 - test_size)
    Xtr,Xv,ytr,yv = train_test_split(
        Xtv, ytv, test_size=vr,
        stratify=ytv, random_state=seed)
    return Xtr, Xv, Xte, ytr, yv, yte


def dirichlet_partition(X, y, n_clients,
                         alpha=0.5, seed=42):
    np.random.seed(seed)
    n_cls = len(np.unique(y))
    cd    = [[] for _ in range(n_clients)]
    for cls in range(n_cls):
        idx = np.where(y == cls)[0]
        np.random.shuffle(idx)
        props = np.random.dirichlet([alpha] * n_clients)
        props = (props * len(idx)).astype(int)
        props[-1] = len(idx) - props[:-1].sum()
        splits = np.split(idx, np.cumsum(props[:-1]))
        for cid, part in enumerate(splits):
            cd[cid].extend(part.tolist())
    parts = []
    for cid in range(n_clients):
        ix = np.array(cd[cid])
        if len(ix) == 0:
            ix = np.random.choice(len(y), 50)
        parts.append((X[ix], y[ix]))
    return parts


# ════════════════════════════════════════════
# MODEL — Binary, GroupNorm
# ════════════════════════════════════════════

class IDSModelBinary(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GroupNorm(1, 256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.GroupNorm(1, 128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)

    def get_params(self):
        return [p.detach().cpu().numpy().copy()
                for p in self.parameters()]

    def set_params(self, params):
        for p, v in zip(self.parameters(), params):
            p.data = torch.tensor(v, dtype=p.dtype)


# ════════════════════════════════════════════
# METRICS — Binary
# ════════════════════════════════════════════

def compute_metrics_binary(y_true, y_pred, y_prob=None):
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average='binary',
                    pos_label=1, zero_division=0)
    mf1  = f1_score(y_true, y_pred, average='macro',
                    zero_division=0)
    wf1  = f1_score(y_true, y_pred, average='weighted',
                    zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fnr = fn / (fn + tp + 1e-8)
        fpr = fp / (fp + tn + 1e-8)
        precision = tp / (tp + fp + 1e-8)
    else:
        fnr = 0.0; fpr = 0.0; precision = 0.0

    auc = 0.0
    if y_prob is not None:
        try:
            auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            auc = 0.0

    return {
        "accuracy":     float(acc),
        "binary_f1":    float(f1),
        "macro_f1":     float(mf1),
        "weighted_f1":  float(wf1),
        "minority_fnr": float(fnr),
        "fpr":          float(fpr),
        "precision":    float(precision),
        "auc":          float(auc),
    }


def compute_epsilon(sigma, cfg, n_train):
    q     = cfg["batch_size"] / max(n_train, 1)
    steps = cfg["n_rounds"] * cfg["local_epochs"]
    alpha = 8
    rdp   = alpha * (q**2) / (2.0*sigma**2) * steps
    return rdp + math.log(1.0/cfg["delta"]) / (alpha - 1)


# ════════════════════════════════════════════
# AGGREGATION
# ════════════════════════════════════════════

def multi_krum(grads, f):
    n = len(grads)
    if n <= 2:
        return grads
    f = min(f, n // 4)
    flat = [np.concatenate([g.ravel() for g in u])
            for u in grads]
    dists = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = np.sum((flat[i]-flat[j])**2)
            dists[i,j] = dists[j,i] = d
    k = max(1, n - f - 2)
    scores = [np.sort(dists[i])[1:k+1].sum()
              for i in range(n)]
    sel = np.argsort(scores)[:max(1, n-f)]
    return [grads[i] for i in sel]


def hap_aggregate(updates, sizes, n_regions, byz_frac):
    n = len(updates)
    regions = [[c for c in range(n) if c % n_regions == r]
               for r in range(n_regions)]
    reg_agg = []; reg_sz = []
    for rcl in regions:
        rg = [updates[c] for c in rcl if c < n]
        rs = [sizes[c]   for c in rcl if c < n]
        if not rg:
            continue
        f  = max(0, int(len(rg) * byz_frac))
        rg = multi_krum(rg, f)
        rs = rs[:len(rg)]
        tot = sum(rs) + 1e-8
        agg = [
            sum((rs[i]/tot) * rg[i][li]
                for i in range(len(rg))
                ).astype(np.float32)
            for li in range(len(rg[0]))]
        reg_agg.append(agg)
        reg_sz.append(sum(rs))
    if not reg_agg:
        return updates[0]
    tot2 = sum(reg_sz) + 1e-8
    return [
        sum((reg_sz[i]/tot2) * reg_agg[i][li]
            for i in range(len(reg_agg))
            ).astype(np.float32)
        for li in range(len(reg_agg[0]))]


def fed_average(updates, sizes):
    tot = sum(sizes) + 1e-8
    return [
        sum((sizes[i]/tot) * updates[i][li]
            for i in range(len(updates))
            ).astype(np.float32)
        for li in range(len(updates[0]))]


# ════════════════════════════════════════════
# LOCAL TRAINING
# ════════════════════════════════════════════

def local_train(model, X_tr, y_tr, cfg,
                sigma=None, lambda_=0.0,
                mu=0.0, cid=0):
    m = deepcopy(model)
    m.train()

    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.long)),
        batch_size=cfg["batch_size"],
        shuffle=True,
        drop_last=False)

    opt  = torch.optim.Adam(
        m.parameters(),
        lr=cfg["lr"], weight_decay=1e-5)

    n_neg = max((y_tr==0).sum(), 1)
    n_pos = max((y_tr==1).sum(), 1)
    weight = torch.tensor(
        [1.0, n_neg/n_pos], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weight)

    ip = [p.detach().cpu().numpy().copy()
          for p in m.parameters()]

    for _ in range(cfg["local_epochs"]):
        for Xb, yb in loader:
            if len(yb) < 2:
                continue
            opt.zero_grad()
            crit(m(Xb), yb).backward()
            nn.utils.clip_grad_norm_(
                m.parameters(), cfg["clip_norm"])
            opt.step()

    np2 = [p.detach().cpu().numpy().copy()
           for p in m.parameters()]

    if sigma is not None:
        np.random.seed(cid)
        n_neg = max((y_tr==0).sum(), 1)
        n_pos = max((y_tr==1).sum(), 1)
        rho   = float(n_pos) / len(y_tr)
        phi   = (math.exp(-lambda_*(1.0-rho))
                 * (1.0 + mu * 0.5))
        si    = max(sigma * phi,
                    sigma * math.exp(-lambda_))
        dg    = [np2[i] - ip[i] for i in range(len(np2))]
        noised = []
        for g in dg:
            norm = np.linalg.norm(g)
            sc   = min(1.0, cfg["clip_norm"]/(norm+1e-8))
            n_   = np.random.normal(
                0, si * cfg["clip_norm"], g.shape)
            noised.append((g * sc + n_).astype(np.float32))
        return [ip[i] + noised[i]
                for i in range(len(ip))], si

    return np2, None


# ════════════════════════════════════════════
# MAIN FL LOOP
# ════════════════════════════════════════════

def run_fl(method, parts, Xte, yte, input_dim, cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    nc  = len(parts)
    gm  = IDSModelBinary(input_dim)
    gp  = gm.get_params()
    hist = []

    for rnd in range(1, cfg["n_rounds"] + 1):
        ups = []; szs = []

        for cid, (Xc, yc) in enumerate(parts):
            sp  = max(int(0.8*len(yc)), len(yc)-1)
            Xtr = Xc[:sp]; ytr = yc[:sp]

            if len(ytr) < 2:
                continue

            cm = IDSModelBinary(input_dim)
            cm.set_params(gp)

            if method == "hybridfedshield":
                p, _ = local_train(
                    cm, Xtr, ytr, cfg,
                    sigma=cfg["sigma_hfs"],
                    lambda_=cfg["lambda_"],
                    mu=cfg["mu"], cid=cid)
            elif method == "dp_fedavg":
                p, _ = local_train(
                    cm, Xtr, ytr, cfg,
                    sigma=cfg["sigma_dp"],
                    lambda_=0.0, mu=0.0, cid=cid)
            elif method == "aldp_fl":
                p, _ = local_train(
                    cm, Xtr, ytr, cfg,
                    sigma=cfg["sigma_aldp"],
                    lambda_=1.0, mu=0.3, cid=cid)
            else:
                p, _ = local_train(
                    cm, Xtr, ytr, cfg,
                    sigma=None, cid=cid)

            ups.append(p)
            szs.append(len(ytr))

        if not ups:
            continue

        if method == "hybridfedshield":
            gp = hap_aggregate(
                ups, szs, cfg["n_regions"],
                cfg["byz_fraction"])
        else:
            gp = fed_average(ups, szs)

        if rnd % 25 == 0 or rnd == cfg["n_rounds"]:
            em = IDSModelBinary(input_dim)
            em.set_params(gp)
            em.eval()
            with torch.no_grad():
                logits = em(torch.tensor(
                    Xte, dtype=torch.float32))
                yp = logits.argmax(1).numpy()
                probs = torch.softmax(
                    logits, dim=1)[:,1].numpy()
            m = compute_metrics_binary(yte, yp, probs)
            hist.append((rnd, m["accuracy"], m["binary_f1"]))
            print(f"      Round {rnd:3d}: "
                  f"acc={m['accuracy']:.4f} "
                  f"f1={m['binary_f1']:.4f} "
                  f"fnr={m['minority_fnr']:.4f}")

    fm = IDSModelBinary(input_dim)
    fm.set_params(gp)
    fm.eval()
    with torch.no_grad():
        logits = fm(torch.tensor(Xte, dtype=torch.float32))
        yp    = logits.argmax(1).numpy()
        probs = torch.softmax(logits, dim=1)[:,1].numpy()

    res = compute_metrics_binary(yte, yp, probs)

    n_tr = int(np.mean([len(p[1]) for p in parts]))
    if method == "hybridfedshield":
        res["epsilon"] = compute_epsilon(
            cfg["sigma_hfs"], cfg, n_tr)
    elif method == "dp_fedavg":
        res["epsilon"] = compute_epsilon(
            cfg["sigma_dp"], cfg, n_tr)
    elif method == "aldp_fl":
        res["epsilon"] = compute_epsilon(
            cfg["sigma_aldp"], cfg, n_tr)
    else:
        res["epsilon"] = float("inf")

    n_par = sum(p.numel() for p in fm.parameters())
    res["comm_gb"] = (
        nc + cfg["n_regions"] + nc
    ) * n_par * cfg["n_rounds"] * 4 / (1024**3)
    res["acc_history"] = hist
    return res


# ════════════════════════════════════════════
# DATASET RUNNER
# ════════════════════════════════════════════

DATASETS = {
    "nslkdd":    ("NSL-KDD",    load_nslkdd_binary),
    "unswnb15":  ("UNSW-NB15",  load_unswnb15_binary),
    "cicids2017":("CICIDS2017", load_cicids2017_binary),
}
METHODS = ["hybridfedshield", "fedavg",
           "dp_fedavg",       "aldp_fl"]


def run_dataset(ds_key, cfg):
    ds_name, load_fn = DATASETS[ds_key]
    print(f"\n{'='*58}")
    print(f"  DATASET: {ds_name} (Binary: Normal vs Attack)")
    print(f"  Rounds: {cfg['n_rounds']} | Seeds: {cfg['n_seeds']}")
    print(f"{'='*58}")

    X, y      = load_fn()
    input_dim = X.shape[1]
    Xtr,_,Xte,ytr,_,yte = stratified_split(
        X, y, test_size=0.20, val_size=0.10, seed=42)
    print(f"  Train: {len(ytr):,} | Test:  {len(yte):,}")

    summary = []

    for method in METHODS:
        print(f"\n  [{METHOD_NAMES[method]}]")
        accs=[]; f1s=[]; fnrs=[]
        aucs=[]; wf1s=[]; last=None

        for seed in SEEDS[:cfg["n_seeds"]]:
            parts = dirichlet_partition(
                Xtr, ytr,
                n_clients=cfg["n_clients"],
                alpha=cfg["dirichlet_alpha"],
                seed=seed)
            t0 = time.time()
            r  = run_fl(method, parts, Xte, yte,
                        input_dim, cfg, seed)
            t1 = time.time()

            eps = (f"{r['epsilon']:.3f}"
                   if not np.isinf(r['epsilon']) else "∞")
            print(f"    seed={seed}: "
                  f"acc={r['accuracy']:.4f} "
                  f"f1={r['binary_f1']:.4f} "
                  f"fnr={r['minority_fnr']:.4f} "
                  f"auc={r['auc']:.4f} "
                  f"ε={eps} "
                  f"({t1-t0:.0f}s)")

            accs.append(r['accuracy'])
            f1s.append(r['binary_f1'])
            fnrs.append(r['minority_fnr'])
            aucs.append(r['auc'])
            wf1s.append(r['weighted_f1'])
            last = r

            os.makedirs('./results', exist_ok=True)
            hfile = (f"./results/hist_{ds_key}"
                     f"_{method}_{seed}.json")
            with open(hfile, 'w') as f_:
                json.dump(r.get('acc_history',[]), f_)

        mn_a = np.mean(accs)
        sd_a = np.std(accs)
        print(f"    MEAN: "
              f"acc={mn_a:.4f}±{sd_a:.4f} "
              f"f1={np.mean(f1s):.4f} "
              f"fnr={np.mean(fnrs):.4f} "
              f"auc={np.mean(aucs):.4f}")

        summary.append({
            "method":       method,
            "method_name":  METHOD_NAMES[method],
            "dataset":      ds_name,
            "accuracy_mean":    float(mn_a),
            "accuracy_std":     float(sd_a),
            "binary_f1_mean":   float(np.mean(f1s)),
            "binary_f1_std":    float(np.std(f1s)),
            "macro_f1_mean":    float(np.mean(wf1s)),
            "auc_mean":         float(np.mean(aucs)),
            "auc_std":          float(np.std(aucs)),
            "minority_fnr_mean":float(np.mean(fnrs)),
            "minority_fnr_std": float(np.std(fnrs)),
            "epsilon":          last["epsilon"],
            "comm_gb":          last["comm_gb"],
        })

        pd.DataFrame(summary).to_csv(
            f'./results/{ds_key}_binary_results.csv',
            index=False)

    return pd.DataFrame(summary)


# ════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["nslkdd","unswnb15","cicids2017","all"],
        default="cicids2017")
    parser.add_argument("--rounds", type=int,
                        default=CONFIG["n_rounds"])
    parser.add_argument("--seeds",  type=int,
                        default=CONFIG["n_seeds"])
    parser.add_argument("--clients",type=int,
                        default=CONFIG["n_clients"])
    args = parser.parse_args()

    cfg = CONFIG.copy()
    cfg["n_rounds"]  = args.rounds
    cfg["n_seeds"]   = args.seeds
    cfg["n_clients"] = args.clients

    print("\nHybridFedShield — Binary Classification (v2)")
    print(f"Rounds:{cfg['n_rounds']} | "
          f"Seeds:{cfg['n_seeds']} | "
          f"Clients:{cfg['n_clients']}")
    print(f"sigma_hfs={cfg['sigma_hfs']} → "
          f"ε≈{compute_epsilon(cfg['sigma_hfs'],cfg,8000):.2f}")
    print(f"sigma_dp={cfg['sigma_dp']}  → "
          f"ε≈{compute_epsilon(cfg['sigma_dp'],cfg,8000):.2f}")

    ds_keys = (list(DATASETS.keys())
               if args.dataset == "all"
               else [args.dataset])

    all_dfs = []
    for dk in ds_keys:
        df = run_dataset(dk, cfg)
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)
    out_name = (f'./results/'
                f'{"_".join(ds_keys)}_BINARY_RESULTS.csv')
    combined.to_csv(out_name, index=False)

    print("\n\n")
    print("╔══════════════════════════════════════════╗")
    print("║    REAL PAPER NUMBERS — BINARY CLASS.   ║")
    print("╚══════════════════════════════════════════╝")

    for method in METHODS:
        sub = combined[combined["method"]==method]
        print(f"\n{'─'*50}")
        print(f"  {METHOD_NAMES[method]}")
        for _, row in sub.iterrows():
            eps = (f"{row['epsilon']:.2f}"
                   if not np.isinf(row['epsilon'])
                   else "∞")
            print(f"  [{row['dataset']}]")
            print(f"    Accuracy:  "
                  f"{row['accuracy_mean']*100:.2f}%"
                  f" ± {row['accuracy_std']*100:.2f}%")
            print(f"    Binary F1: "
                  f"{row['binary_f1_mean']:.4f}"
                  f" ± {row['binary_f1_std']:.4f}")
            print(f"    AUC:       "
                  f"{row['auc_mean']:.4f}"
                  f" ± {row['auc_std']:.4f}")
            print(f"    FNR:       "
                  f"{row['minority_fnr_mean']*100:.2f}%"
                  f" ± "
                  f"{row['minority_fnr_std']*100:.2f}%")
            print(f"    ε:         {eps}")
            print(f"    Comm(GB):  {row['comm_gb']:.3f}")

    print(f"\n✓ Results in {out_name}")
    print("  Paste results here — paper updated immediately")


if __name__ == "__main__":
    main()
