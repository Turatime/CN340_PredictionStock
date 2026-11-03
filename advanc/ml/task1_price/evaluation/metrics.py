"""RMSE in baht and helpers to turn predicted returns into prices."""
from __future__ import annotations

import numpy as np

from advanc.ml.task1_price.config import TARGET_SCALE


def to_price(close, ret_bps):
    return np.asarray(close) * (1.0 + np.asarray(ret_bps) / TARGET_SCALE)


def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def direction_acc(close, y_true, y_pred) -> float:
    """Share of rows where the predicted move has the same sign as the real move (ties excluded)."""
    real = np.sign(np.asarray(y_true) - np.asarray(close))
    pred = np.sign(np.asarray(y_pred) - np.asarray(close))
    mask = (real != 0) & (pred != 0)
    return float(np.mean(real[mask] == pred[mask])) if mask.any() else float("nan")


def price_scores(close, y_true, y_pred, naive_rmse: float | None = None) -> dict:
    out = {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred),
           "dir_acc": direction_acc(close, y_true, y_pred), "n": int(len(y_true))}
    if naive_rmse:
        out["rmse_vs_naive"] = out["rmse"] / naive_rmse
    return out
