"""Walk-forward with NESTED hyper-parameter tuning (tuning never sees the test days).

For every outer fold (train = all days before the test day, expanding window, refit before every session):
  1. inner split of the TRAINING days only: first 70% = inner-train, last 30% = inner-validation (time order kept)
  2. every setting in the pre-declared GRID is fitted on inner-train and scored on inner-validation
     score = balanced accuracy (mean recall of the two classes); ties -> the original default setting, then the earlier setting in the list
  3. the winning setting is refitted on ALL training days and predicts the test day
The grids and the criterion below were fixed BEFORE the first run (2026-11-01) and are not changed after seeing results.
Output: results/tuned_expanding_block<N>/  (same file layout as run_wfv.py, plus "_selected" = chosen setting per fold)
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import run_wfv as R
from dataset import build

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
SEEDS = R.SEEDS
MIN_TRAIN = R.MIN_TRAIN

# ---------------------------------------------------------------- pre-declared grids (default setting first)
GRID = {
    "logreg": [dict(C=c) for c in (0.5, 0.05, 0.2, 2.0)],
    "ann": [dict(hidden=h, alpha=a) for h in (8, 4, 16) for a in (0.1, 1.0)],
    "cnn": [dict(filters=f, epochs=e) for f in (8, 4, 16) for e in (60, 30)],
}
DEFAULT = {k: v[0] for k, v in GRID.items()}      # = the settings used in every earlier run
VAL_FRAC, MIN_VAL = 0.3, 8


# ---------------------------------------------------------------- parametrised models
def fit_logreg(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


def fit_ann(Xtr, ytr, Xte, hidden, alpha):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    ps = []
    for sd in SEEDS:
        Xo, yo = R.oversample(A, ytr, np.random.default_rng(sd))
        m = MLPClassifier(hidden_layer_sizes=(hidden,), alpha=alpha, max_iter=500, random_state=sd).fit(Xo, yo)
        ps.append(m.predict_proba(B)[:, 1])
    return np.mean(ps, axis=0)


class Cnn(nn.Module):
    def __init__(self, f, c_in=3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c_in, f, 3, padding=1), nn.ReLU(), nn.Conv1d(f, f, 3, padding=1), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(f, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_cnn(Str, ytr, Ste, filters, epochs):
    mu, sd_ = Str.mean(axis=(0, 1)), Str.std(axis=(0, 1)) + 1e-9
    A = torch.tensor(((Str - mu) / sd_).transpose(0, 2, 1), dtype=torch.float32)
    B = torch.tensor(((Ste - mu) / sd_).transpose(0, 2, 1), dtype=torch.float32)
    y = torch.tensor(ytr, dtype=torch.float32)
    pos_w = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), dtype=torch.float32)
    ps = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Cnn(filters)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-2)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        for _ in range(epochs):
            net.train(); opt.zero_grad(); lossf(net(A), y).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            ps.append(torch.sigmoid(net(B)).numpy())
    return np.mean(ps, axis=0)


FIT = {"logreg": fit_logreg, "ann": fit_ann, "cnn": fit_cnn}


def bal_acc(y, p):
    rec = [np.mean(p[y == c] == c) for c in (0, 1) if (y == c).any()]
    return float(np.mean(rec))


def select(model, A, ytr):
    """Pick a setting using ONLY the training days (A = features of the training days, time-ordered)."""
    n = len(ytr)
    nv = max(MIN_VAL, int(round(VAL_FRAC * n)))
    a, b = np.arange(0, n - nv), np.arange(n - nv, n)
    assert a.max() < b.min()
    scores = []
    for cfg in GRID[model]:
        p = FIT[model](A[a], ytr[a], A[b], **cfg)
        scores.append(bal_acc(ytr[b], (p > 0.5).astype(int)))
    best = int(np.argmax(scores))             # argmax returns the first maximum -> default setting wins ties
    return GRID[model][best], scores


def run_session(d, block):
    X, S, y, dates = d["X"], d["seq"], d["y"], d["dates"]
    n = len(y)
    names = ["always_not_up", "always_up", "prev_label", "logreg", "ann", "cnn"]
    preds = {k: np.full(n, -1) for k in names}
    probs = {k: np.full(n, np.nan) for k in ["logreg", "ann", "cnn"]}
    exp_freq = np.full(n, np.nan)
    folds, slices, selected = [], [], {k: [] for k in FIT}
    start = MIN_TRAIN
    while start < n:
        end = min(start + block, n)
        tr, te = np.arange(0, start), np.arange(start, end)
        assert tr.max() < te.min()
        preds["always_not_up"][te] = 0
        preds["always_up"][te] = 1
        preds["prev_label"][te] = y[te - 1]
        q = y[tr].mean()
        exp_freq[te] = np.where(y[te] == 1, q, 1 - q)
        for k, A, B in [("logreg", X[tr], X[te]), ("ann", X[tr], X[te]), ("cnn", S[tr], S[te])]:
            cfg, scores = select(k, A, y[tr])
            p = FIT[k](A, y[tr], B, **cfg)
            probs[k][te] = p
            preds[k][te] = (p > 0.5).astype(int)
            selected[k].append(dict(fold=len(folds) + 1, cfg=cfg, inner_scores=[round(s, 4) for s in scores]))
        folds.append(dict(fold=len(folds) + 1, n_train=int(len(tr)), n_test=int(len(te)),
                          train_from=str(dates[tr[0]]), train_to=str(dates[tr[-1]]),
                          test_from=str(dates[te[0]]), test_to=str(dates[te[-1]])))
        slices.append((start - MIN_TRAIN, end - MIN_TRAIN))
        start = end
    mask = preds["always_not_up"] != -1
    yt = y[mask]
    out = {}
    for k, p in preds.items():
        pt = p[mask]
        r = R.prf(yt, pt)
        r.update(R.fold_stats((pt == yt).astype(float), slices))
        if k not in ("always_not_up", "always_up"):
            r["perm_p_acc"] = R.perm_p(yt, pt, R.acc)
            r["perm_p_f1"] = R.perm_p(yt, pt, R.f1)
        out[k] = r
    out["coin_flip"] = dict(acc=0.5, n=int(len(yt)), expected=True, **R.fold_stats(np.full(len(yt), 0.5), slices))
    ef = exp_freq[mask]
    out["random_by_train_share"] = dict(acc=float(ef.mean()), n=int(len(yt)), expected=True, **R.fold_stats(ef, slices))
    table = pd.DataFrame({"date": np.array(dates)[mask], "y_true": yt,
                          **{f"pred_{k}": preds[k][mask] for k in preds},
                          **{f"prob_{k}": probs[k][mask] for k in probs}})
    return out, table, folds, selected


def self_test(d):
    """With the DEFAULT setting the parametrised models must reproduce run_wfv.py exactly."""
    tr, te = np.arange(0, 50), np.arange(50, 53)
    for k, f0, A, B in [("logreg", R.fit_predict_logreg, d["X"][tr], d["X"][te]),
                        ("ann", R.fit_predict_ann, d["X"][tr], d["X"][te]),
                        ("cnn", R.fit_predict_cnn, d["seq"][tr], d["seq"][te])]:
        p0 = f0(A, d["y"][tr], B)
        p1 = FIT[k](A, d["y"][tr], B, **DEFAULT[k])
        assert np.allclose(p0, p1, atol=1e-6), f"default {k} differs from run_wfv"
    print("self-test OK: default settings reproduce run_wfv.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--block", type=int, default=1)
    a = ap.parse_args()
    out_dir = R.HERE / "results" / f"tuned_expanding_block{a.block}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = R.find_data(a.ticker)
    status = R.check_manifest(path)
    data = build(str(path))
    self_test(data["afternoon"])
    results, all_folds, all_sel = {}, {}, {}
    for sess in ["afternoon", "morning"]:
        d = data[sess]
        print(f"== {a.ticker} {sess} [tuned]: samples={len(d['y'])}", flush=True)
        res, table, folds, sel = run_session(d, a.block)
        results[sess], all_folds[sess], all_sel[sess] = res, folds, sel
        table.to_csv(out_dir / f"{a.ticker}_{sess}_predictions.csv", index=False)
    results["_config"] = dict(ticker=a.ticker, window="expanding", window_days=None, block=a.block, min_train=MIN_TRAIN,
                              seeds=SEEDS, data_file=path.name, data_vs_run1=status, tuning=dict(
                                  grid=GRID, default=DEFAULT, criterion="inner-validation balanced accuracy", val_frac=VAL_FRAC, min_val=MIN_VAL))
    results["_folds"] = all_folds
    results["_selected"] = all_sel
    json.dump(results, open(out_dir / f"{a.ticker}_results.json", "w"), indent=2, default=float)
    for sess in ["afternoon", "morning"]:
        print(f"\n### {a.ticker} {sess} [tuned]")
        cols = ["n", "acc", "acc_fold_mean", "acc_fold_min", "acc_fold_max", "precision", "recall", "f1_up"]
        print(pd.DataFrame(results[sess]).T.reindex(columns=cols).round(3).to_string())
