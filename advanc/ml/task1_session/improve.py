"""Can the chosen models be made better? Tries new features and other ways to fit.

Everything is scored walk-forward: the model is refit every 5 trading days on all days
before them, the way the live run will retrain. The last 60 days are test (the same
days as compare.py), the 120 days before are val. Every choice (feature set, variant,
shrinkage) is made on val; test is read once at the end.

Feature sets
  chosen    the features picked in results/<round>/chosen_model.json
  reselect  forward + backward selection over every group plus "extra", on the days
            before val only

Variants (each with the chosen model's kind of regularization, no new grid search)
  single    the chosen model alone
  ens       mean of Ridge, RandomForest and HistGB (forecast combination,
            Rapach, Strauss, Zhou 2010)
  huber     ens with losses that give less weight to big days (Huber for Ridge,
            absolute error for HistGB)
  volscale  ens on the target divided by its recent volatility, scaled back after
  recency   ens with weights halving every 250 trading days
Each variant is also shrunk toward naive: forecast = naive + lambda * model move, with
lambda picked on val (Campbell and Thompson 2008 argue for such restrictions when
the signal is weak).

    python -m advanc.ml.task1_session.improve [--rounds afternoon] [--jobs 2]
"""
from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from advanc.ml.task1_price.data.splits import day_folds
from advanc.ml.task1_price.evaluation.metrics import rmse, to_price
from advanc.ml.task1_price.evaluation.report import md_table
from advanc.ml.task1_price.selection.sfs import run_selection
from advanc.ml.task1_session.config import N_TEST_DAYS, RANDOM_STATE, RESULTS_DIR, ROUNDS, TICKER
from advanc.ml.task1_session.data.dataset import build_dataset, load_sources
from advanc.ml.task1_session.evaluation.extra import diebold_mariano, exact_hit_rate
from advanc.ml.task1_session.features.build import GROUPS, feature_list
from advanc.ml.task1_session.pipeline import selector_model

OUT = RESULTS_DIR / "improve"
N_VAL_WF = 120
STEP = 5
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
HALF_LIFE = 250
VOL_WINDOW = 60


def make(name: str, robust: bool = False):
    if name == "Ridge":
        est = HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=500) if robust \
            else RidgeCV(alphas=np.logspace(-1, 4, 11))
        return Pipeline([("scale", StandardScaler()), ("model", est)])
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=50, max_features="sqrt",
                                     n_jobs=1, random_state=RANDOM_STATE)
    if name == "HistGB":
        return HistGradientBoostingRegressor(loss="absolute_error" if robust else "squared_error",
                                             max_iter=200, learning_rate=0.02, max_depth=2, min_samples_leaf=50,
                                             l2_regularization=1.0, early_stopping=False,
                                             random_state=RANDOM_STATE)
    raise ValueError(name)


def _fit(model, X, y, w):
    if w is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        return model.fit(X, y, model__sample_weight=w)
    return model.fit(X, y, sample_weight=w)


VARIANTS = {
    "single": {"models": None},
    "ens": {"models": ["Ridge", "RandomForest", "HistGB"]},
    "huber": {"models": ["Ridge", "RandomForest", "HistGB"], "robust": True},
    "volscale": {"models": ["Ridge", "RandomForest", "HistGB"], "volscale": True},
    "recency": {"models": ["Ridge", "RandomForest", "HistGB"], "recency": True},
}


def walk_forward(frame: pd.DataFrame, feats: list, eval_days: list, spec: dict, single: str) -> np.ndarray:
    """Predicted return (bps) for each eval day, refitting every STEP days on earlier days."""
    frame = frame.sort_values("date").reset_index(drop=True)
    # Volatility of past targets known before each row (a target is known by the next row).
    vol = frame["y_ret_bps"].shift(1).rolling(VOL_WINDOW, min_periods=20).std().bfill().values
    out = pd.Series(np.nan, index=frame.index)
    models = spec["models"] or [single]
    for start in range(0, len(eval_days), STEP):
        block = eval_days[start:start + STEP]
        tr = frame.index[frame["date"] < block[0]]
        te = frame.index[frame["date"].isin(block)]
        X, y = frame.loc[tr, feats].values, frame.loc[tr, "y_ret_bps"].values
        scale_tr = vol[tr] if spec.get("volscale") else np.ones(len(tr))
        w = None
        if spec.get("recency"):
            age = len(tr) - 1 - np.arange(len(tr))
            w = 0.5 ** (age / HALF_LIFE)
        preds = []
        for name in models:
            m = _fit(make(name, spec.get("robust", False)), X, y / scale_tr, w)
            preds.append(m.predict(frame.loc[te, feats].values))
        scale_te = vol[te] if spec.get("volscale") else 1.0
        out.loc[te] = np.mean(preds, axis=0) * scale_te
    return out.loc[frame["date"].isin(eval_days)].values


def _select(frame, cands, before, log):
    tr = frame[frame["date"] < before].reset_index(drop=True)
    days = sorted(tr["date"].unique())
    folds = day_folds(tr["date"].dt.date, [pd.Timestamp(d).date() for d in days])
    cands = [c for c in cands if tr[c].std() > 0]
    return run_selection(tr, cands, folds, log=log, model_fn=selector_model).chosen


def run(round_name: str, log=print) -> dict:
    chosen = json.loads((RESULTS_DIR / round_name / "chosen_model.json").read_text())
    interval = chosen["interval"]
    src = load_sources(interval)
    all_days = sorted(build_dataset(load_sources("1h"), round_name, feature_list(round_name, ("base",)))["date"])
    eval_days = all_days[-(N_VAL_WF + N_TEST_DAYS):]
    val_days, test_days = eval_days[:N_VAL_WF], eval_days[N_VAL_WF:]

    cands = feature_list(round_name, tuple(GROUPS[round_name]))
    feature_sets = {"chosen": chosen["features"]}
    sel_frame = build_dataset(src, round_name, cands)
    feature_sets["reselect"] = _select(sel_frame, cands, val_days[0], log)
    log(f"{round_name}: reselect -> {feature_sets['reselect']}")

    rows, preds = [], {}
    for fs, feats in feature_sets.items():
        frame = build_dataset(src, round_name, feats).sort_values("date").reset_index(drop=True)
        ev = frame[frame["date"].isin(eval_days)].reset_index(drop=True)
        if len(ev) != len(eval_days):
            raise ValueError(f"{round_name}/{fs}: {len(ev)} of {len(eval_days)} eval days have every feature")
        is_val = ev["date"].isin(val_days).values
        y, base = ev["y_price"].values, ev["close"].values
        for vname, spec in VARIANTS.items():
            ret = walk_forward(frame, feats, eval_days, spec, chosen["model"])
            val_scores = {lam: rmse(y[is_val], to_price(base[is_val], lam * ret[is_val])) for lam in LAMBDAS}
            lam = min(val_scores, key=lambda k: (round(val_scores[k], 6), -k))
            for shrink in (False, True):
                lam_used = lam if shrink else 1.0
                p = to_price(base, lam_used * ret)
                dm = diebold_mariano(y[~is_val], p[~is_val], base[~is_val])
                key = f"{fs}/{vname}{'/shrunk' if shrink else ''}"
                preds[key] = p
                rows.append({"round": round_name, "features": fs, "variant": vname, "shrunk": shrink,
                             "lambda": lam_used, "n_features": len(feats),
                             "val_rmse": rmse(y[is_val], p[is_val]), "val_naive": rmse(y[is_val], base[is_val]),
                             "test_rmse": rmse(y[~is_val], p[~is_val]), "test_naive": rmse(y[~is_val], base[~is_val]),
                             "dm_p": dm["p_value"], "test_exact_hit": exact_hit_rate(y[~is_val], p[~is_val])})
            log(f"{round_name} {fs:8s} {vname:9s} lambda {lam:.2f} val {rows[-2]['val_rmse']:.4f} "
                f"/ shrunk {rows[-1]['val_rmse']:.4f} test {rows[-2]['test_rmse']:.4f} / {rows[-1]['test_rmse']:.4f}")
    df = pd.DataFrame(rows)
    df["val_vs_naive"] = df["val_rmse"] / df["val_naive"]
    df["test_vs_naive"] = df["test_rmse"] / df["test_naive"]
    pd.DataFrame({"date": ev["date"], "split": np.where(is_val, "val", "test"), "y_price": y,
                  "naive": base, **preds}).to_csv(OUT / f"{round_name}_predictions.csv", index=False)
    return {"round": round_name, "interval": interval, "scores": df, "feature_sets": feature_sets}


def _job(r):
    warnings.filterwarnings("ignore")
    lines = []
    res = run(r, log=lines.append)
    (OUT / f"{r}.log").write_text("\n".join(map(str, lines)))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", nargs="+", default=list(ROUNDS), choices=list(ROUNDS))
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(_job, args.rounds))
    df = pd.concat([r["scores"] for r in results], ignore_index=True)
    df.to_csv(OUT / "improve.csv", index=False)
    lines = [f"# {TICKER} session close: improving the chosen models", "",
             f"Written by `improve.py`. Walk-forward, refit every {STEP} days. Val = {N_VAL_WF} days, "
             f"test = last {N_TEST_DAYS} days (same test days as compare.py). Ratios < 1 beat naive. "
             "`dm_p` = one-sided Diebold-Mariano p-value vs naive on test.", ""]
    best = {}
    for r in results:
        x = r["scores"].sort_values("val_rmse").reset_index(drop=True)
        lines += [f"## {r['round']} round ({r['interval']})", ""]
        for fs, feats in r["feature_sets"].items():
            lines.append(f"- `{fs}` ({len(feats)}): {', '.join(feats)}")
        cols = ["features", "variant", "shrunk", "lambda", "val_vs_naive", "test_vs_naive", "test_rmse",
                "test_naive", "dm_p", "test_exact_hit"]
        lines += ["", md_table(x[cols]), ""]
        b = x.iloc[0]
        best[r["round"]] = {k: (v.item() if hasattr(v, "item") else v) for k, v in b.items()}
        best[r["round"]]["feature_list"] = r["feature_sets"][b["features"]]
        lines += [f"**Best on val:** {b['features']} / {b['variant']}{' / shrunk' if b['shrunk'] else ''} "
                  f"(lambda {b['lambda']:.2f}): val {b['val_vs_naive']:.3f}, test {b['test_vs_naive']:.3f} "
                  f"of naive, DM p {b['dm_p']:.3f}", ""]
    (OUT / "best.json").write_text(json.dumps(best, indent=2, default=str))
    (OUT / "IMPROVE.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
