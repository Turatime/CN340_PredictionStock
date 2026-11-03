"""Forecast the move in price steps directly, instead of a return that is rounded after.

The target becomes the number of SET price steps from the base price to the target price
(ADVANC 200-400 baht: 1 step = 1 baht), clipped to -3..+3. Classifiers give a probability
for each step; two ways to turn them into a price on the grid:
  mean   base + step * the whole number of steps nearest the expected number of steps;
         exactly half way (e.g. +0.5) goes to the side nearer the base price (best for RMSE)
  mode   base + step * most likely number of steps (best for exact hits)
Compared with the regression ensemble of improve.py (+ rounding), walk-forward on the same
val (120 days) and test (60 days) days, with the same features.

    python -m advanc.ml.task1_session.ticks
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from advanc.ml.task1_price.evaluation.metrics import rmse
from advanc.ml.task1_price.evaluation.report import md_table
from advanc.ml.task1_session import improve as I
from advanc.ml.task1_session.config import N_TEST_DAYS, RANDOM_STATE, RESULTS_DIR, ROUNDS, TICKER
from advanc.ml.task1_session.data.dataset import build_dataset, load_sources
from advanc.ml.task1_session.evaluation.extra import diebold_mariano, exact_hit_rate, round_to_tick, tick_size
from advanc.ml.task1_session.features.build import feature_list

CLIP = 3
CLASSES = np.arange(-CLIP, CLIP + 1)


def classifiers():
    return {"Logit": Pipeline([("scale", StandardScaler()),
                               ("model", LogisticRegression(C=0.05, max_iter=2000))]),
            "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=50,
                                                   max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1),
            "HistGB": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.02, max_depth=2,
                                                     min_samples_leaf=50, l2_regularization=1.0,
                                                     early_stopping=False, random_state=RANDOM_STATE),
            "ANN": Pipeline([("scale", StandardScaler()),
                             ("model", MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, max_iter=2000,
                                                     early_stopping=True, validation_fraction=0.15,
                                                     n_iter_no_change=20, random_state=RANDOM_STATE))])}


def nearest_steps(expected: np.ndarray) -> np.ndarray:
    """Whole number of steps nearest the expected move; a tie (x.5) goes toward zero."""
    e = np.asarray(expected, dtype=float)
    return np.sign(e) * np.ceil(np.abs(e) - 0.5)


def answer(prob: np.ndarray, value: np.ndarray, base, tick, tau: float = 0.5) -> np.ndarray:
    """Price on the grid from class probabilities. The expected move e (in steps) becomes
    sign(e) * ceil(|e| - tau), at least 0: with tau 0.5 that is the nearest whole step (a tie
    goes toward the base); a larger tau moves only when the model is surer."""
    e = (np.asarray(prob) * np.asarray(value)).sum(axis=1)
    k = np.sign(e) * np.maximum(0.0, np.ceil(np.abs(e) - tau))
    return np.asarray(base, dtype=float) + np.asarray(tick, dtype=float) * k


def steps(frame: pd.DataFrame):
    tick = np.array([tick_size(x) for x in frame["close"]])
    k = np.round((frame["y_price"].values - frame["close"].values) / tick).astype(int)
    return tick, k


def walk_forward_probs(frame, feats, eval_days, names):
    """Mean class probabilities of the chosen classifiers for each eval day (refit every
    STEP days), plus the average real move of the clipped tail classes in train."""
    frame = frame.sort_values("date").reset_index(drop=True)
    tick, k = steps(frame)
    kc = np.clip(k, -CLIP, CLIP)
    out = np.full((len(frame), len(CLASSES)), np.nan)
    value = np.tile(CLASSES.astype(float), (len(frame), 1))
    for start in range(0, len(eval_days), I.STEP):
        block = eval_days[start:start + I.STEP]
        tr = np.where(frame["date"] < block[0])[0]
        te = np.where(frame["date"].isin(block))[0]
        X = frame.loc[tr, feats].values
        probs = []
        for name in names:
            m = classifiers()[name].fit(X, kc[tr])
            p = np.zeros((len(te), len(CLASSES)))
            p[:, np.searchsorted(CLASSES, m.classes_)] = m.predict_proba(frame.loc[te, feats].values)
            probs.append(p)
        out[te] = np.mean(probs, axis=0)
        # a clipped class stands for every bigger move: use their mean size in train
        for c in (-CLIP, CLIP):
            sel = kc[tr] == c
            if sel.any():
                value[te, np.where(CLASSES == c)[0][0]] = k[tr][sel].mean()
    keep = frame["date"].isin(eval_days).values
    return out[keep], value[keep], tick[keep]


def run(round_name: str) -> pd.DataFrame:
    chosen = json.loads((RESULTS_DIR / round_name / "chosen_model.json").read_text())
    feats, interval = chosen["features"], chosen["interval"]
    src = load_sources(interval)
    all_days = sorted(build_dataset(load_sources("1h"), round_name, feature_list(round_name, ("base",)))["date"])
    eval_days = all_days[-(I.N_VAL_WF + N_TEST_DAYS):]
    val_days = eval_days[:I.N_VAL_WF]
    frame = build_dataset(src, round_name, feats).sort_values("date").reset_index(drop=True)
    ev = frame[frame["date"].isin(eval_days)].reset_index(drop=True)
    is_val = ev["date"].isin(val_days).values
    y, base = ev["y_price"].values, ev["close"].values

    preds = {"naive": base}
    reg = I.walk_forward(frame, feats, eval_days, I.VARIANTS["volscale"], chosen["model"])
    preds["regression ensemble, rounded"] = round_to_tick(base * (1 + reg / 1e4))
    for names, label in ((["Logit"], "Logit"), (["RandomForest"], "RandomForest"), (["HistGB"], "HistGB"),
                         (["ANN"], "ANN"), (["Logit", "RandomForest", "HistGB"], "ensemble")):
        prob, value, tick = walk_forward_probs(frame, feats, eval_days, names)
        preds[f"steps {label}, mean"] = base + tick * nearest_steps((prob * value).sum(axis=1))
        preds[f"steps {label}, mode"] = base + tick * CLASSES[prob.argmax(axis=1)]
    pd.DataFrame({"date": ev["date"], "split": np.where(is_val, "val", "test"), "y_price": y, **preds}).to_csv(
        RESULTS_DIR / "improve" / f"{round_name}_ticks_predictions.csv", index=False)
    rows = []
    for name, p in preds.items():
        rows.append({"round": round_name, "method": name,
                     "val_rmse": rmse(y[is_val], p[is_val]), "test_rmse": rmse(y[~is_val], p[~is_val]),
                     "val_vs_naive": rmse(y[is_val], p[is_val]) / rmse(y[is_val], base[is_val]),
                     "test_vs_naive": rmse(y[~is_val], p[~is_val]) / rmse(y[~is_val], base[~is_val]),
                     "dm_p": diebold_mariano(y[~is_val], p[~is_val], base[~is_val])["p_value"] if name != "naive" else np.nan,
                     "val_exact": exact_hit_rate(y[is_val], p[is_val]), "test_exact": exact_hit_rate(y[~is_val], p[~is_val]),
                     "test_days_not_naive": int((p[~is_val] != base[~is_val]).sum())})
    return pd.DataFrame(rows)


def main() -> int:
    warnings.filterwarnings("ignore")
    out = RESULTS_DIR / "improve"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([run(r) for r in ROUNDS], ignore_index=True)
    df.to_csv(out / "ticks.csv", index=False)
    lines = [f"# {TICKER} session close: forecasting price steps directly", "",
             "Written by `ticks.py`. Walk-forward like improve.py, same val (120) and test (60) days. "
             "Every forecast is a price on the SET grid. `test_days_not_naive` = test days where the "
             "forecast differs from naive.", ""]
    for r in ROUNDS:
        lines += [f"## {r} round", "", md_table(df[df["round"] == r].drop(columns="round").reset_index(drop=True)), ""]
    (out / "TICKS.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
