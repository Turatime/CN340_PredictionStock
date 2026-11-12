"""Walk-forward evaluation of ANN and CNN vs. baselines for "up / not up" per session.

Usage examples
    python run_wfv.py KBANK                                  # expanding window, refit every 5 days (run 1)
    python run_wfv.py KBANK --block 1                        # expanding window, refit before every session
    python run_wfv.py KBANK --window rolling --block 1       # only the last 35 days are used for training

Walk-forward = train on the PAST only, test on the NEXT block, then slide forward.
No hyper-parameter tuning on the test blocks: every setting is fixed in advance.
Results are written to results/<window>_block<N>/ so that runs never overwrite each other.
"""
import argparse, hashlib, json, sys, warnings
from pathlib import Path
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

HERE = Path(__file__).resolve().parent
MIN_TRAIN = 35        # first training window (days)
SEEDS = [0, 1, 2, 3, 4]


def find_data(ticker):
    """CSV lives in data/ (as in the repo folder) or next to the scripts."""
    for base in (HERE / "data", HERE):
        p = base / f"{ticker}_5m.csv"
        if p.exists():
            return p
    raise FileNotFoundError(f"{ticker}_5m.csv not found in {HERE/'data'} or {HERE}")


def check_manifest(path):
    """Warn if the data file is not the one the first run used (results would not be comparable)."""
    mf = HERE / "results" / "DATA_MANIFEST.json"
    if not mf.exists():
        return "no manifest"
    m = json.loads(mf.read_text()).get(path.name)
    if m is None:
        return "file not in manifest"
    same = hashlib.sha256(path.read_bytes()).hexdigest() == m["sha256"]
    if not same:
        print(f"WARNING: {path.name} differs from the data used in run 1 (see results/DATA_MANIFEST.json)")
    return "same as run 1" if same else "DIFFERENT from run 1"


# ---------------------------------------------------------------- models (unchanged from run 1)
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


def shared_features(summary, dates, sess):
    """OPTIONAL ANN input (--ann-features shared): the same 4 features for both sessions, from the daily summary.
    afternoon: today's morning (ret, range, volume/mean of previous 5 mornings) + yesterday's afternoon return.
    morning:   yesterday's afternoon (ret, range, volume/mean of the 5 afternoons before) + yesterday's morning return.
    Rows with fewer than 7 earlier days are NaN and are dropped from training only."""
    s_ = summary
    mr = (s_.m_close / s_.m_open - 1).to_numpy(); ar = (s_.a_close / s_.a_open - 1).to_numpy()
    mg = ((s_.m_high - s_.m_low) / s_.m_open).to_numpy(); ag = ((s_.a_high - s_.a_low) / s_.a_open).to_numpy()
    mv, av = s_.m_vol.to_numpy(float), s_.a_vol.to_numpy(float)
    out = np.full((len(dates), 4), np.nan)
    for r, dt in enumerate(dates):
        i = s_.index.get_loc(dt)
        if i < 7:
            continue
        if sess == "afternoon":
            out[r] = [mr[i], mg[i], mv[i] / mv[i - 5:i].mean(), ar[i - 1]]
        else:
            out[r] = [ar[i - 1], ag[i - 1], av[i - 1] / av[i - 6:i - 1].mean(), mr[i - 1]]
    return out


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


def fold_stats(correct, slices):
    """correct = per-day 0/1 (or expected) correctness; slices = [(a, b)] fold positions in the test array."""
    per = [float(np.mean(correct[a:b])) for a, b in slices]
    return dict(acc_fold_mean=float(np.mean(per)), acc_fold_min=min(per), acc_fold_max=max(per), fold_acc=per)


# ---------------------------------------------------------------- walk-forward
def run_session(d, window, window_days, block, Xann=None):
    X, S, y, dates = d["X"], d["seq"], d["y"], d["dates"]
    n = len(y)
    names = ["always_not_up", "always_up", "prev_label", "logreg", "ann", "cnn"]
    preds = {k: np.full(n, -1) for k in names}
    probs = {k: np.full(n, np.nan) for k in ["logreg", "ann", "cnn"]}
    exp_freq = np.full(n, np.nan)          # expected correctness of "random guess with the training share of ups"
    folds, slices = [], []
    start = MIN_TRAIN
    while start < n:
        end = min(start + block, n)
        lo = 0 if window == "expanding" else max(0, start - window_days)
        tr, te = np.arange(lo, start), np.arange(start, end)          # train strictly BEFORE test
        assert tr.max() < te.min()
        if window == "rolling":
            assert len(tr) == min(window_days, start)
        preds["always_not_up"][te] = 0
        preds["always_up"][te] = 1
        preds["prev_label"][te] = y[te - 1]                           # outcome of the previous session (known)
        q = y[tr].mean()
        exp_freq[te] = np.where(y[te] == 1, q, 1 - q)
        for k, f, A, B in [("logreg", fit_predict_logreg, X[tr], X[te]),
                           ("ann", fit_predict_ann, X[tr] if Xann is None else Xann[tr], X[te] if Xann is None else Xann[te]),
                           ("cnn", fit_predict_cnn, S[tr], S[te])]:
            ytr_ = y[tr]
            if k == "ann" and Xann is not None:                       # drop rows without enough history (training only)
                ok = np.isfinite(A).all(axis=1); A, ytr_ = A[ok], ytr_[ok]
            p = f(A, ytr_, B)
            probs[k][te] = p
            preds[k][te] = (p > 0.5).astype(int)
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
        r = prf(yt, pt)
        r.update(fold_stats((pt == yt).astype(float), slices))
        if k not in ("always_not_up", "always_up"):
            r["perm_p_acc"] = perm_p(yt, pt, acc)
            r["perm_p_f1"] = perm_p(yt, pt, f1)
        out[k] = r
    # references that are expected values, not predictions
    out["coin_flip"] = dict(acc=0.5, n=int(len(yt)), expected=True, **fold_stats(np.full(len(yt), 0.5), slices))
    ef = exp_freq[mask]
    out["random_by_train_share"] = dict(acc=float(ef.mean()), n=int(len(yt)), expected=True, **fold_stats(ef, slices))
    table = pd.DataFrame({"date": np.array(dates)[mask], "y_true": yt,
                          **{f"pred_{k}": preds[k][mask] for k in preds},
                          **{f"prob_{k}": probs[k][mask] for k in probs}})
    return out, table, folds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--window", choices=["expanding", "rolling"], default="expanding")
    ap.add_argument("--window-days", type=int, default=35, help="training length for --window rolling")
    ap.add_argument("--block", type=int, default=5, help="test days per fold = days between refits")
    ap.add_argument("--ann-features", choices=["team", "shared"], default="team",
                    help="team = the 5 original features (default, reproduces the published numbers); "
                         "shared = EXPERIMENTAL 4 features common to both sessions (see experiments/)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tag = f"{'expanding' if a.window == 'expanding' else 'rolling' + str(a.window_days)}_block{a.block}"
    if a.ann_features == "shared":
        tag += "_annshared"                                           # separate results folder, never overwrites run 1
    out_dir = Path(a.out) if a.out else HERE / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    path = find_data(a.ticker)
    manifest_status = check_manifest(path)
    data = build(str(path))
    results, all_folds = {}, {}
    for sess in ["afternoon", "morning"]:
        d = data[sess]
        print(f"== {a.ticker} {sess} [{tag}]: samples={len(d['y'])}, up={d['y'].sum()} ({d['y'].mean():.0%}), features={d['feature_names']}")
        Xann = shared_features(data["summary"], d["dates"], sess) if a.ann_features == "shared" else None
        res, table, folds = run_session(d, a.window, a.window_days, a.block, Xann)
        results[sess] = res
        all_folds[sess] = folds
        table.to_csv(out_dir / f"{a.ticker}_{sess}_predictions.csv", index=False)
    results["_config"] = dict(ticker=a.ticker, window=a.window, window_days=a.window_days if a.window == "rolling" else None, ann_features=a.ann_features,
                              block=a.block, min_train=MIN_TRAIN, seeds=SEEDS, data_file=path.name, data_vs_run1=manifest_status)
    results["_folds"] = all_folds
    json.dump(results, open(out_dir / f"{a.ticker}_results.json", "w"), indent=2, default=float)
    for sess in ["afternoon", "morning"]:
        print(f"\n### {a.ticker} {sess} [{tag}]")
        cols = ["n", "acc", "acc_fold_mean", "acc_fold_min", "acc_fold_max", "precision", "recall", "f1_up"]
        print(pd.DataFrame(results[sess]).T.reindex(columns=cols).round(3).to_string())
