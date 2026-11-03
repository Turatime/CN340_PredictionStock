"""Walk-forward evaluation of ANN and CNN vs. simple baselines for "up / not up" per session.

Usage:  python run_wfv.py KBANK
Walk-forward = train on the PAST only, test on the NEXT block, then slide forward.
No hyper-parameter tuning on the test blocks: every setting below is fixed in advance.
"""
import json, sys, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from dataset import build

warnings.filterwarnings("ignore")
torch.set_num_threads(2)

MIN_TRAIN = 35        # first training window (days)
BLOCK = 5             # test block length (days)
SEEDS = [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- models
def oversample(X, y, rng):
    """Duplicate minority-class rows so both classes are equally common (training data only)."""
    idx1, idx0 = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(idx1) == 0 or len(idx0) == 0:
        return X, y
    small, big = (idx1, idx0) if len(idx1) < len(idx0) else (idx0, idx1)
    extra = rng.choice(small, size=len(big) - len(small), replace=True)
    keep = np.concatenate([big, small, extra])
    return X[keep], y[keep]


def fit_predict_logreg(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


def fit_predict_ann(Xtr, ytr, Xte):
    """Small MLP (ANN). Averaged over several random seeds to reduce luck."""
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    ps = []
    for sd in SEEDS:
        Xo, yo = oversample(A, ytr, np.random.default_rng(sd))
        m = MLPClassifier(hidden_layer_sizes=(8,), alpha=0.1, max_iter=500, random_state=sd).fit(Xo, yo)
        ps.append(m.predict_proba(B)[:, 1])
    return np.mean(ps, axis=0)


class Cnn1d(nn.Module):
    def __init__(self, c_in=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, 8, 3, padding=1), nn.ReLU(),
            nn.Conv1d(8, 8, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(8, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_predict_cnn(Str, ytr, Ste):
    """1-D CNN reading the bar sequence (channels: cumulative return, range, relative volume)."""
    mu, sd_ = Str.mean(axis=(0, 1)), Str.std(axis=(0, 1)) + 1e-9      # per-channel stats from TRAIN only
    A = torch.tensor(((Str - mu) / sd_).transpose(0, 2, 1), dtype=torch.float32)
    B = torch.tensor(((Ste - mu) / sd_).transpose(0, 2, 1), dtype=torch.float32)
    y = torch.tensor(ytr, dtype=torch.float32)
    pos_w = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), dtype=torch.float32)
    ps = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Cnn1d()
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-2)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        for _ in range(60):                                          # fixed number of epochs, no early stopping on test
            net.train(); opt.zero_grad(); lossf(net(A), y).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            ps.append(torch.sigmoid(net(B)).numpy())
    return np.mean(ps, axis=0)


# ---------------------------------------------------------------- metrics
def prf(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(acc=float((p == y).mean()), precision=prec, recall=rec, f1_up=f1,
                n_pred_up=int(p.sum()), n_actual_up=int(y.sum()), n=int(len(y)))


def perm_p(y, p, stat, n=2000, seed=0):
    """P(random pairing of the same predictions with shuffled labels does at least as well)."""
    rng = np.random.default_rng(seed)
    obs = stat(y, p)
    cnt = sum(stat(rng.permutation(y), p) >= obs for _ in range(n))
    return (cnt + 1) / (n + 1)


acc = lambda y, p: (y == p).mean()
f1 = lambda y, p: prf(y, p)["f1_up"]


# ---------------------------------------------------------------- walk-forward
def run_session(name, d):
    X, S, y, dates = d["X"], d["seq"], d["y"], d["dates"]
    n = len(y)
    preds = {k: np.full(n, -1) for k in ["always_not_up", "prev_label", "logreg", "ann", "cnn"]}
    probs = {k: np.full(n, np.nan) for k in ["logreg", "ann", "cnn"]}
    start = MIN_TRAIN
    while start < n:
        end = min(start + BLOCK, n)
        tr, te = np.arange(0, start), np.arange(start, end)          # train strictly BEFORE test
        assert tr.max() < te.min()
        preds["always_not_up"][te] = 0
        # "same as the previous session's outcome" (known when predicting)
        preds["prev_label"][te] = y[te - 1]
        for k, f, A, B in [("logreg", fit_predict_logreg, X[tr], X[te]),
                           ("ann", fit_predict_ann, X[tr], X[te]),
                           ("cnn", fit_predict_cnn, S[tr], S[te])]:
            p = f(A, y[tr], B)
            probs[k][te] = p
            preds[k][te] = (p > 0.5).astype(int)
        start = end
    mask = preds["always_not_up"] != -1
    out = {}
    for k, p in preds.items():
        r = prf(y[mask], p[mask])
        if k not in ("always_not_up",):
            r["perm_p_acc"] = perm_p(y[mask], p[mask], acc)
            r["perm_p_f1"] = perm_p(y[mask], p[mask], f1)
        out[k] = r
    table = pd.DataFrame({"date": np.array(dates)[mask], "y_true": y[mask],
                          **{f"pred_{k}": preds[k][mask] for k in preds},
                          **{f"prob_{k}": probs[k][mask] for k in probs}})
    return out, table


if __name__ == "__main__":
    ticker = sys.argv[1]
    data = build(f"{ticker}_5m.csv")
    results = {}
    for sess in ["afternoon", "morning"]:
        d = data[sess]
        print(f"== {ticker} {sess}: samples={len(d['y'])}, up={d['y'].sum()} ({d['y'].mean():.0%}), features={d['feature_names']}")
        res, table = run_session(sess, d)
        results[sess] = res
        table.to_csv(f"results/{ticker}_{sess}_predictions.csv", index=False)
    json.dump(results, open(f"results/{ticker}_results.json", "w"), indent=2, default=float)
    for sess, res in results.items():
        print(f"\n### {ticker} {sess}")
        print(pd.DataFrame(res).T[["n", "n_actual_up", "n_pred_up", "acc", "precision", "recall", "f1_up", "perm_p_acc", "perm_p_f1"]].round(3).to_string())
