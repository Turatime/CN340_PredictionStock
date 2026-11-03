"""Causal features for Task 1. Every value at row t only uses bars that closed at or before t.

Lookbacks are written in minutes and converted to bars with `config.bars`, so the
same feature means the same time span on 1m and 5m data. What each feature is,
why it is here and where the idea comes from is in `features/README.md`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_price.config import SESSION_MINUTES, bars

FEATURE_NAMES = [
    "ret_1bar", "ret_15m", "ret_30m", "ret_60m",
    "rv_15m", "rv_60m", "hl_range_15m", "close_loc_15m", "rsi_14",
    "sma_gap_15m", "sma_gap_60m", "vwap_gap",
    "vol_rel_15m", "signed_vol_15m", "zero_vol_frac_15m",
    "day_ret", "gap", "dist_day_high", "dist_day_low", "prev_day_ret",
    "tod", "is_afternoon",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder (1978) RSI with exponential smoothing alpha = 1/n."""
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.where(loss > 0, 100.0).where(gain.notna())


def build_features(grid: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Returns a frame with FEATURE_NAMES, same index as `grid` (sorted by time)."""
    g = grid.sort_index()
    k15, k30, k60 = bars(15, interval), bars(30, interval), bars(60, interval)
    close, high, low, vol = g["close"], g["high"], g["low"], g["volume"]
    lc = np.log(close)
    r1 = lc.diff()

    f = pd.DataFrame(index=g.index)
    # momentum / reversal
    f["ret_1bar"] = r1
    f["ret_15m"] = lc - lc.shift(k15)
    f["ret_30m"] = lc - lc.shift(k30)
    f["ret_60m"] = lc - lc.shift(k60)
    # volatility and position in the recent range
    f["rv_15m"] = r1.rolling(k15, min_periods=max(2, k15)).std()
    f["rv_60m"] = r1.rolling(k60, min_periods=max(2, k60)).std()
    hi15, lo15 = high.rolling(k15).max(), low.rolling(k15).min()
    f["hl_range_15m"] = (hi15 - lo15) / close
    span = (hi15 - lo15).replace(0, np.nan)
    f["close_loc_15m"] = ((close - lo15) / span).fillna(0.5).where(hi15.notna())
    f["rsi_14"] = _rsi(close, 14)
    # distance from averages
    f["sma_gap_15m"] = close / close.rolling(k15).mean() - 1.0
    f["sma_gap_60m"] = close / close.rolling(k60).mean() - 1.0
    tp_vol = ((high + low + close) / 3.0) * vol
    cum_pv = tp_vol.groupby(g["date"]).cumsum()
    cum_v = vol.groupby(g["date"]).cumsum()
    vwap = (cum_pv / cum_v.replace(0, np.nan)).fillna(close)
    f["vwap_gap"] = np.log(close / vwap)
    # volume / order flow
    v15, v60 = vol.rolling(k15).sum(), vol.rolling(k60).sum()
    f["vol_rel_15m"] = np.log((v15 + 1.0) / (v60 * k15 / k60 + 1.0))
    signed = (np.sign(r1).fillna(0.0) * vol).rolling(k15).sum()
    f["signed_vol_15m"] = (signed / v15.replace(0, np.nan)).fillna(0.0).where(v15.notna())
    f["zero_vol_frac_15m"] = (vol == 0).astype(float).rolling(k15).mean()
    # day context
    f["day_ret"] = np.log(close / g["day_open"])
    f["gap"] = np.log(g["day_open"] / g["prev_close"])
    f["dist_day_high"] = np.log(close / high.groupby(g["date"]).cummax())
    f["dist_day_low"] = np.log(close / low.groupby(g["date"]).cummin())
    f["prev_day_ret"] = np.log(g["prev_close"] / g["prev_open"])
    # time of day (prediction time = bar close)
    t_end = g["t_end"]
    minutes = t_end.dt.hour * 60 + t_end.dt.minute
    afternoon = (g["session"] == "afternoon").astype(float)
    start = np.where(afternoon == 1.0, 14 * 60, 10 * 60)
    f["tod"] = ((minutes - start) + afternoon * SESSION_MINUTES) / (2 * SESSION_MINUTES)
    f["is_afternoon"] = afternoon
    return f[FEATURE_NAMES]
