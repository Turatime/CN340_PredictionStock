"""One walk-forward block: fit on the W target days before the block, forecast every day of
the block with its forecast-time image.

Inside the W days, the last 20% (at least 1 day) are a holdout that is never fitted: it
stops training (lowest holdout MSE over all its images, patience 6) and picks lambda
(shrinkage toward naive, task1_ml.core.pick_lambda, the rounded RMSE of its forecast-time
images). The block days are never used for either. Days whose target is an XD day (morning
round) are left out of fitting and of the stopping loss. The result is the mean of 3 seeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from task1_cnn import data as D
from task1_cnn.model import Config, fit_predict
from task1_ml import core as C

SEEDS = (0, 1, 2)
HOLDOUT = 0.2
_DATA: dict = {}


def dataset(ticker: str, round_name: str, n_bars: int):
    key = (ticker, round_name, n_bars)
    if key not in _DATA:
        _DATA[key] = D.load(ticker, round_name, n_bars)
    return _DATA[key]


def bars_in_image(images) -> np.ndarray:
    """Number of bars drawn in each image (every bar inks its middle, high-low column)."""
    return np.asarray(images)[:, :, 1::3].any(axis=1).sum(axis=1)


def split_days(all_days: np.ndarray, start, window: int | None, strict: bool = True):
    """(fit days, holdout days): the `window` days before start (all if None), last 20% held out.
    strict=False uses every earlier day when there are fewer than `window` (step B tuning before
    fold 1: 20 days earlier than the fold, 5m data has 114 days, W = 125)."""
    past = all_days[all_days < np.datetime64(pd.Timestamp(start))]
    if window is not None:
        if len(past) < window and strict:
            raise ValueError(f"window {window} needs {window} days before {pd.Timestamp(start).date()}, "
                             f"only {len(past)}")
        past = past[-window:]
    n_ho = max(1, int(round(HOLDOUT * len(past))))
    return past[:-n_ho], past[-n_ho:]


def run_block(ticker: str, round_name: str, cfg: Config, window: int | None, block_days: list,
              seeds=SEEDS, strict: bool = True) -> dict:
    meta, X = dataset(ticker, round_name, cfg.n_bars)
    dates = meta["date"].values
    all_days = np.unique(dates)
    block = np.array(sorted(pd.to_datetime(block_days)), dtype="datetime64[ns]")
    fit_d, ho_d = split_days(all_days, block[0], window, strict)
    clean = meta["xd"].values == 0
    fc = meta["forecast"].values
    if cfg.train_on == "full":
        clean = clean & (bars_in_image(X) == cfg.n_bars)
    elif cfg.train_on == "forecast":
        clean = clean & fc
    elif cfg.train_on != "all":
        raise ValueError(cfg.train_on)
    tr = np.isin(dates, fit_d) & clean
    ho = np.isin(dates, ho_d) & clean
    ho_fc = np.isin(dates, ho_d) & fc
    te = np.isin(dates, block) & fc
    y = meta["y_bps"].values
    p_ho, p_te, epochs = [], [], []
    for s in seeds:
        (a, b), ep = fit_predict(cfg, X[tr], y[tr], X[ho], y[ho], [X[ho_fc], X[te]], s)
        p_ho.append(a)
        p_te.append(b)
        epochs.append(ep)
    p_ho, p_te = np.mean(p_ho, axis=0), np.mean(p_te, axis=0)
    h = meta[ho_fc]
    lam = C.pick_lambda(h["y_price"].values, h["base"].values, h["base"].values * p_ho / 1e4)
    got = meta[te][["date", "base", "y_price"]].assign(move=lambda d: d["base"].values * p_te / 1e4, image=True)
    # a block day without a full forecast-time image is sent as naive (move 0)
    missing = [d for d in block if d not in set(got["date"].values)]
    if missing:
        rows = meta[np.isin(dates, missing)].groupby("date")[["base", "y_price"]].first().reset_index()
        got = pd.concat([got, rows.assign(move=0.0, image=False)], ignore_index=True)
        if len(rows) < len(missing):
            raise ValueError(f"{ticker} {round_name}: no rows at all for some of {missing}")
    got = got.sort_values("date").reset_index(drop=True)
    got["lam"] = lam
    return {"pred": got, "lam": lam, "epochs": epochs, "fit_days": len(fit_d), "holdout_days": len(ho_d),
            "train_images": int(tr.sum()), "first_fit": pd.Timestamp(fit_d[0]).date() if len(fit_d) else None}


def blocks(days: list, size: int) -> list:
    return [days[i:i + size] for i in range(0, len(days), size)]


def priced(pred: pd.DataFrame) -> pd.DataFrame:
    """Price sent with lambda (the rule) and with lambda = 1 (raw CNN), both rounded to tick."""
    out = pred.copy()
    out["pred"] = C.round_to_tick(out["base"].values + out["lam"].values * out["move"].values)
    out["pred_raw"] = C.round_to_tick(out["base"].values + out["move"].values)
    return out
