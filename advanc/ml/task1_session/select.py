"""Every Task 1 choice made inside train only (target days up to config.TRAIN_END).

For each round and each bar interval x feature-group set, on the train days:
  1. feature selection, forward then backward, scored by a multinomial Logit on the move
     in price steps (classes -3..+3)
  2. for the best two interval/group sets (by that Logit score), a small grid per
     classifier (Logit, RandomForest, HistGB), the move threshold `tau` and a shrink of the
     probabilities toward the train class shares (a simple calibration)
Every score is walk-forward CV on 3 expanding folds of the train days: the RMSE of the
grid price the classifier would send, over the RMSE of naive, pooled over the folds.

Writes results/select/<round>.json: one candidate per classifier (the finalists).

    python -m advanc.ml.task1_session.select [--rounds afternoon] [--fast]
"""
from __future__ import annotations

import argparse
import itertools
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from advanc.ml.task1_price.data.splits import day_folds
from advanc.ml.task1_session import ticks as T
from advanc.ml.task1_session.config import RANDOM_STATE, RESULTS_DIR, ROUNDS, TRAIN_END
from advanc.ml.task1_session.data.dataset import build_dataset, load_sources
from advanc.ml.task1_session.features.build import feature_list
from advanc.ml.task1_session.split import train_mask

OUT = RESULTS_DIR / "select"
INTERVALS = ("5m", "15m", "30m", "1h")
GROUP_SETS = (("base", "detail"), ("base", "detail", "market", "world"),
              ("base", "detail", "market", "world", "extra"))
TAUS = (0.5, 0.6, 0.75)
SHRINKS = (0.0, 0.3, 0.6)
GRIDS = {
    "Logit": [{"C": c} for c in (0.01, 0.05, 0.2, 1.0)],
    "RandomForest": [{"max_depth": d, "min_samples_leaf": l} for d, l in itertools.product((2, 3, 5), (20, 50))],
    "HistGB": [{"max_depth": d, "learning_rate": lr, "min_samples_leaf": l}
               for d, lr, l in itertools.product((2, 3), (0.02, 0.05), (30, 60))],
}
FAST_GRIDS = {k: v[:1] for k, v in GRIDS.items()}
SELECT_C = 0.1


def make(name: str, params: dict):
    if name == "Logit":
        return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(C=params["C"], max_iter=2000))])
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1,
                                      **params)
    if name == "HistGB":
        return HistGradientBoostingClassifier(max_iter=200, l2_regularization=1.0, early_stopping=False,
                                              random_state=RANDOM_STATE, **params)
    raise ValueError(name)


def fit_probs(name, params, X_fit, k_fit, X_pred):
    """Class probabilities on X_pred (columns = ticks.CLASSES), the train class shares and
    the value of each class (clipped tails = mean real move of that tail in the fit rows)."""
    kc = np.clip(k_fit, -T.CLIP, T.CLIP)
    m = make(name, params).fit(X_fit, kc)
    p = np.zeros((len(X_pred), len(T.CLASSES)))
    p[:, np.searchsorted(T.CLASSES, m.classes_)] = m.predict_proba(X_pred)
    prior = np.array([(kc == c).mean() for c in T.CLASSES])
    value = T.CLASSES.astype(float).copy()
    for c in (-T.CLIP, T.CLIP):
        if (kc == c).any():
            value[T.CLASSES == c] = k_fit[kc == c].mean()
    return p, prior, value


def score_probs(frame: pd.DataFrame, feats: list, name: str, params: dict, folds) -> list:
    """Out-of-fold (probs, prior, value, rows) per fold; frame holds train days only."""
    tick, k = T.steps(frame)
    X = frame[feats].values
    out = []
    for fit_idx, val_idx in folds:
        p, prior, value = fit_probs(name, params, X[fit_idx], k[fit_idx], X[val_idx])
        out.append((p, prior, value, val_idx))
    return out


def ratio(frame, scored, tau: float, shrink: float) -> float:
    tick, _ = T.steps(frame)
    y, base = frame["y_price"].values, frame["close"].values
    se_m = se_n = 0.0
    for p, prior, value, idx in scored:
        q = (1 - shrink) * p + shrink * prior
        pred = T.answer(q, np.tile(value, (len(idx), 1)), base[idx], tick[idx], tau)
        se_m += ((y[idx] - pred) ** 2).sum()
        se_n += ((y[idx] - base[idx]) ** 2).sum()
    return float(np.sqrt(se_m / se_n))


def select_features(frame, cands, folds, log) -> tuple[list, float]:
    """Forward then backward with the Logit scorer; the better of the two subsets."""
    score = lambda fs: ratio(frame, score_probs(frame, fs, "Logit", {"C": SELECT_C}, folds), 0.5, 0.0)  # noqa: E731
    chosen, best, left = [], 1.0, list(cands)
    while left:
        trial = {f: score(chosen + [f]) for f in left}
        f, s = min(trial.items(), key=lambda kv: kv[1])
        if s >= best - 1e-6:
            break
        chosen.append(f), left.remove(f)
        best = s
    fwd, fwd_s = list(chosen), best
    current, cur_s = list(cands), score(list(cands))
    while len(current) > 1:
        trial = {f: score([g for g in current if g != f]) for f in current}
        f, s = min(trial.items(), key=lambda kv: kv[1])
        if s > cur_s + 1e-6:
            break
        current.remove(f)
        cur_s = s
    log(f"    forward {len(fwd)} feats {fwd_s:.4f} | backward {len(current)} feats {cur_s:.4f}")
    return (fwd, fwd_s) if fwd_s <= cur_s else (current, cur_s)


def train_frame(round_name, interval, groups):
    cands = feature_list(round_name, groups)
    f = build_dataset(load_sources(interval), round_name, cands)
    f = f[train_mask(f)].sort_values("date").reset_index(drop=True)
    assert f["date"].max() <= pd.Timestamp(TRAIN_END)
    cands = [c for c in cands if f[c].std() > 0]
    return f, cands


def run_round(round_name, intervals=INTERVALS, group_sets=GROUP_SETS, fast=False, log=print) -> dict:
    screen = []
    for iv in intervals:
        for gs in group_sets:
            f, cands = train_frame(round_name, iv, gs)
            if f["date"].nunique() < 80:
                log(f"  {iv} {'+'.join(gs)}: {f['date'].nunique()} train days, skipped")
                continue
            folds = day_folds(f["date"].dt.date, [d.date() for d in sorted(f["date"])])
            log(f"  {iv} {'+'.join(gs)}: {len(f)} train days, {len(cands)} candidates")
            feats, s = select_features(f, cands, folds, log)
            screen.append({"interval": iv, "groups": list(gs), "features": feats, "logit_cv_ratio": s,
                           "train_days": len(f)})
    screen.sort(key=lambda r: r["logit_cv_ratio"])
    grids = FAST_GRIDS if fast else GRIDS
    cand = []
    for name, grid in grids.items():
        best = None
        for sc in screen[:2]:
            f, _ = train_frame(round_name, sc["interval"], tuple(sc["groups"]))
            folds = day_folds(f["date"].dt.date, [d.date() for d in sorted(f["date"])])
            for params in grid:
                scored = score_probs(f, sc["features"], name, params, folds)
                for tau, shrink in itertools.product(TAUS, SHRINKS):
                    r = ratio(f, scored, tau, shrink)
                    # ties go to the simpler setting: smaller grid index, lower tau, more shrink
                    if best is None or r < best["cv_ratio"] - 1e-9:
                        best = {"classifier": name, "interval": sc["interval"], "groups": sc["groups"],
                                "features": sc["features"], "params": params, "tau": tau, "shrink": shrink,
                                "cv_ratio": r, "train_days": sc["train_days"]}
        log(f"  {name}: {best['interval']} {'+'.join(best['groups'])} {best['params']} tau {best['tau']} "
            f"shrink {best['shrink']} cv {best['cv_ratio']:.4f}")
        cand.append(best)
    return {"round": round_name, "train_end": TRAIN_END, "screen": screen, "candidates": cand}


def _job(args):
    r, fast = args
    warnings.filterwarnings("ignore")
    lines = []
    res = run_round(r, fast=fast, log=lines.append)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{r}.json").write_text(json.dumps(res, indent=2, default=str))
    (OUT / f"{r}.log").write_text("\n".join(lines))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", nargs="+", default=list(ROUNDS), choices=list(ROUNDS))
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args(argv)
    with ProcessPoolExecutor(max_workers=len(args.rounds)) as ex:
        for res in ex.map(_job, [(r, args.fast) for r in args.rounds]):
            print(res["round"], [(c["classifier"], c["interval"], round(c["cv_ratio"], 4)) for c in res["candidates"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
