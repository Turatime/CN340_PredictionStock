"""Features for both rounds. Every value uses only prices known when the forecast is made.

Returns are in basis points (1 bp = 0.01%). History features are computed on the
daily table at the close of a day; the afternoon round adds features of the
current day's morning session.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_session.config import TARGET_SCALE

HIST_FEATURES = ["ret_1d", "ret_5d", "ret_20d", "morn_ret", "aft_ret", "gap", "range_1d", "close_loc",
                 "vol_ratio", "vola_20", "rsi_14", "ma_dist_5", "ma_dist_20", "dist_high_20"]
MORNING_FEATURES = ["gap_today", "morn_ret_today", "morn_oc", "morn_range", "morn_loc",
                    "morn_vol_ratio", "last_hour_ret"]
CALENDAR_FEATURES = ["dow"]

MORNING_ROUND_FEATURES = HIST_FEATURES + CALENDAR_FEATURES
AFTERNOON_ROUND_FEATURES = ["h_" + f for f in HIST_FEATURES] + MORNING_FEATURES + CALENDAR_FEATURES


def _bps(a, b):
    return (a / b - 1.0) * TARGET_SCALE


def _loc(x, lo, hi):
    """Where x sits between lo and hi (0 = low, 1 = high, 0.5 when the range is zero)."""
    rng = hi - lo
    return ((x - lo) / rng.where(rng > 0)).fillna(0.5)


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def history_features(day: pd.DataFrame) -> pd.DataFrame:
    """Features as of the close of each day (row d uses days <= d only)."""
    c, prev = day["close"], day["close"].shift(1)
    f = pd.DataFrame(index=day.index)
    f["ret_1d"] = _bps(c, prev)
    f["ret_5d"] = _bps(c, c.shift(5))
    f["ret_20d"] = _bps(c, c.shift(20))
    f["morn_ret"] = _bps(day["m_close"], prev)
    f["aft_ret"] = _bps(c, day["m_close"])
    f["gap"] = _bps(day["open"], prev)
    f["range_1d"] = _bps(day["high"], day["low"])
    f["close_loc"] = _loc(c, day["low"], day["high"])
    f["vol_ratio"] = day["vol"] / day["vol"].rolling(20).mean()
    f["vola_20"] = f["ret_1d"].rolling(20).std()
    f["rsi_14"] = _rsi(c)
    f["ma_dist_5"] = _bps(c, c.rolling(5).mean())
    f["ma_dist_20"] = _bps(c, c.rolling(20).mean())
    f["dist_high_20"] = _bps(c, c.rolling(20).max())
    return f[HIST_FEATURES]


def morning_features(day: pd.DataFrame) -> pd.DataFrame:
    """Features of day d's morning session (known at 12:30 of day d)."""
    prev = day["close"].shift(1)
    mc = day["m_close"]
    f = pd.DataFrame(index=day.index)
    f["gap_today"] = _bps(day["open"], prev)
    f["morn_ret_today"] = _bps(mc, prev)
    f["morn_oc"] = _bps(mc, day["open"])
    f["morn_range"] = _bps(day["m_high"], day["m_low"])
    f["morn_loc"] = _loc(mc, day["m_low"], day["m_high"])
    f["morn_vol_ratio"] = day["m_vol"] / day["m_vol"].shift(1).rolling(20).mean()
    f["last_hour_ret"] = _bps(mc, day["m_last_open"])
    return f[MORNING_FEATURES]
