"""Overfitting check of the v2 walk-forward (separate models, one fit per fold).

For each stock, round, fold and model: fit once on the window before the fold with the
features and parameters that fold chose (results/walkforward/v2/selections.json, params.json),
then score
  train_raw : the same rows it was fitted on, full move (lambda = 1)
  test_raw  : the days of the fold, full move (lambda = 1)
  test_lam  : the days of the fold, move times the fold's lambda (what was used)
Every number is RMSE of the rounded price / RMSE of naive on the same rows.
A model that overfits has train_raw well below 1 and test_raw above 1.

    python -m task1_ml.overfit [--tag v2]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from advanc.ml.task1_session.evaluation.extra import round_to_tick
from task1_ml import core as C

MODELS = C.PRIMARY + ["Ensemble"]


def ratio(y, close, move) -> float:
    return C.scores(y, round_to_tick(close + move), close)["ratio"]


def run(tag: str = "v2") -> pd.DataFrame:
    d = C.RESULTS / "walkforward" / tag
    sel = {(s["ticker"], s["period"]): s for s in json.loads((d / "selections.json").read_text())}
    prm = {(p["ticker"], p["period"], p["approach"]): p["params"] for p in json.loads((d / "params.json").read_text())}
    windows = json.loads((d / "choice.json").read_text())["windows"]
    frames = {(t, r): C.load_frame(t, r) for t in C.TICKERS for r in C.ROUNDS}
    folds = C.make_folds(C.eval_days(list(frames.values())))
    rows = []
    for (t, r), frame in frames.items():
        w = C.parse_window(windows[t][r])
        dates = frame["date"].values
        all_days = np.unique(dates)
        for i, fold in enumerate(folds, 1):
            feats = sel[(t, str(i))][r]
            params = prm[(t, str(i), f"separate:{r}")]
            tr = np.isin(dates, C._train_days(all_days, np.datetime64(pd.Timestamp(fold[0])), w))
            te = np.isin(dates, np.array(pd.to_datetime(fold), dtype="datetime64[ns]"))
            X = frame[feats].values if feats else np.zeros((len(frame), 0))
            fit_tr = C.fit_moves(MODELS, params, X[tr], frame.loc[tr], X[tr], frame.loc[tr, "close"].values)
            fit_te = C.fit_moves(MODELS, params, X[tr], frame.loc[tr], X[te], frame.loc[te, "close"].values)
            ytr, ctr = frame.loc[tr, "y_price"].values, frame.loc[tr, "close"].values
            yte, cte = frame.loc[te, "y_price"].values, frame.loc[te, "close"].values
            for m in MODELS:
                lam = C.lam_of(params, m)
                rows.append({"ticker": t, "round": r, "fold": i, "model": m, "n_features": len(feats),
                             "train_rows": int(tr.sum()), "lam": lam,
                             "train_raw": ratio(ytr, ctr, fit_tr[m]), "test_raw": ratio(yte, cte, fit_te[m]),
                             "test_lam": ratio(yte, cte, lam * fit_te[m])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    a = ap.parse_args()
    t = run(a.tag)
    out = C.RESULTS / "walkforward" / a.tag
    t.to_csv(out / "overfit.csv", index=False)
    s = t.groupby(["ticker", "round", "model"])[["train_raw", "test_raw", "test_lam", "n_features", "lam"]].mean()
    s.round(3).to_csv(out / "overfit_summary.csv")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
