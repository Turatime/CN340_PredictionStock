"""ML with the live method on every bar interval: which interval gives the best forecast?

The step method used before the clean split: classifier on the move in price steps, answer =
whole number of steps nearest the expected move. Morning: RandomForest, afternoon: HistGB.
Each interval uses the features selected for it in compare.py (on days before val only).
Walk-forward, refit every 5 days on every earlier day the interval has data for.

  short  val 20 + test 20 days (2026-08-31..10-28): every interval, 1m included (1m data
         starts 2026-07-20), the same days as the CNN in advanc/cnn/task1_session/intervals.py
  long   val 60 + test 60 days (2026-04-30..10-28): 5m, 15m, 30m, 1h

    python -m advanc.ml.task1_session.intervals
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from advanc.ml.task1_price.evaluation.metrics import rmse
from advanc.ml.task1_price.evaluation.report import md_table
from advanc.ml.task1_session import ticks as T
from advanc.ml.task1_session.config import INTERVALS, RESULTS_DIR, ROUNDS, TICKER
from advanc.ml.task1_session.data.dataset import build_dataset, load_sources
from advanc.ml.task1_session.evaluation.extra import diebold_mariano, exact_hit_rate
from advanc.ml.task1_session.features.build import DETAIL_DAY, DETAIL_MORNING, feature_list

# features computed from the bars of the interval being tested; every other feature comes
# from 1h bars of ADVANC, SET50 or world markets, whatever the interval
FROM_INTERVAL = set(DETAIL_DAY) | set(DETAIL_MORNING) | {"d_imb", "m_imb"}

OUT = RESULTS_DIR / "intervals"
MODELS = {"morning": ["RandomForest"], "afternoon": ["HistGB"]}  # the step models live before the clean split
STUDIES = {"short": {"compare": "A", "n_val": 20, "n_test": 20, "intervals": INTERVALS},
           "long": {"compare": "B", "n_val": 60, "n_test": 60, "intervals": ("5m", "15m", "30m", "1h")}}


def eval_days(round_name: str, n_val: int, n_test: int):
    days = sorted(build_dataset(load_sources("1h"), round_name, feature_list(round_name, ("base",)))["date"])
    ev = days[-(n_val + n_test):]
    return ev, ev[:n_val]


def run_one(study: str, round_name: str, interval: str) -> tuple[dict, pd.DataFrame]:
    cfg = STUDIES[study]
    chosen = json.loads((RESULTS_DIR / "compare" / cfg["compare"] / f"{interval}_base+detail+market+world"
                         / round_name / "chosen_model.json").read_text())
    feats = chosen["features"]
    ev_days, val_days = eval_days(round_name, cfg["n_val"], cfg["n_test"])
    frame = build_dataset(load_sources(interval), round_name, feats).sort_values("date").reset_index(drop=True)
    ev = frame[frame["date"].isin(ev_days)].reset_index(drop=True)
    if len(ev) != len(ev_days):
        raise ValueError(f"{study}/{round_name}/{interval}: {len(ev)} of {len(ev_days)} eval days")
    prob, value, tick = T.walk_forward_probs(frame, feats, ev_days, MODELS[round_name])
    base, y = ev["close"].values, ev["y_price"].values
    pred = base + tick * T.nearest_steps((prob * value).sum(axis=1))
    v, t = ev["date"].isin(val_days).values, ~ev["date"].isin(val_days).values
    own = [f for f in feats if f in FROM_INTERVAL]
    row = {"study": study, "round": round_name, "interval": interval, "method": "ML",
           "uses_interval_features": bool(own),
           "label": interval if own else f"{interval} (no {interval} feature chosen)",
           "model": MODELS[round_name][0], "n_features": len(feats),
           "train_days_at_val": int((frame["date"] < val_days[0]).sum()),
           "val_rmse": rmse(y[v], pred[v]), "val_naive": rmse(y[v], base[v]),
           "test_rmse": rmse(y[t], pred[t]), "test_naive": rmse(y[t], base[t]),
           "dm_p": diebold_mariano(y[t], pred[t], base[t])["p_value"],
           "test_exact": exact_hit_rate(y[t], pred[t]), "test_days_not_naive": int((pred[t] != base[t]).sum()),
           "features": ", ".join(feats)}
    row["val_vs_naive"] = row["val_rmse"] / row["val_naive"]
    row["test_vs_naive"] = row["test_rmse"] / row["test_naive"]
    preds = pd.DataFrame({"study": study, "round": round_name, "interval": interval, "method": "ML",
                          "date": ev["date"], "split": np.where(v, "val", "test"), "y_price": y,
                          "naive": base, "pred": pred})
    return row, preds


def main() -> int:
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    for study, cfg in STUDIES.items():
        for r in ROUNDS:
            for iv in cfg["intervals"]:
                row, p = run_one(study, r, iv)
                rows.append(row)
                preds.append(p)
                print(f"{study} {r} {iv}: val {row['val_vs_naive']:.3f} test {row['test_vs_naive']:.3f} "
                      f"(train {row['train_days_at_val']} days)")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ml_intervals.csv", index=False)
    pd.concat(preds).to_csv(OUT / "ml_predictions.csv", index=False)
    cols = ["label", "train_days_at_val", "n_features", "val_vs_naive", "test_vs_naive", "test_rmse",
            "test_naive", "dm_p", "test_exact", "test_days_not_naive"]
    lines = [f"# {TICKER} ML (live step method) by bar interval", ""]
    for study in STUDIES:
        for r in ROUNDS:
            lines += [f"## {study}, {r} round", "", md_table(df[(df.study == study) & (df["round"] == r)][cols]), ""]
    (OUT / "ML_INTERVALS.md").write_text("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
