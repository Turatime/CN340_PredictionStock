"""Features from the other interval (1m data for a 5m model, 5m data for a 1m model).

They are attached with an as-of join on bar close time, so a row at time T only
sees bars of the other interval that closed at or before T.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_price.config import bars
from advanc.ml.task1_price.data.loader import load_bars, to_session_grid

# 5m data goes back ~4 months, so it can give multi-day context to the 1m model.
CROSS_FROM_5M = ["x5_ret_1bar", "x5_rv_60m", "x5_ret_1d", "x5_ret_5d", "x5_rv_5d", "x5_dist_5d_high"]
# 1m data shows what happened inside the last 5-minute bar.
CROSS_FROM_1M = ["x1_ret_1bar", "x1_rv_5m", "x1_rv_15m", "x1_zero_vol_frac_15m",
                 "x1_close_loc_5m", "x1_signed_vol_5m"]

BARS_PER_DAY = {"1m": 300, "5m": 60}  # regular-session bars per trading day


def _from_5m(g: pd.DataFrame) -> pd.DataFrame:
    lc = np.log(g["close"])
    r1 = lc.diff()
    day, week = BARS_PER_DAY["5m"], 5 * BARS_PER_DAY["5m"]
    out = pd.DataFrame(index=g.index)
    out["x5_ret_1bar"] = r1
    out["x5_rv_60m"] = r1.rolling(bars(60, "5m")).std()
    out["x5_ret_1d"] = lc - lc.shift(day)
    out["x5_ret_5d"] = lc - lc.shift(week)
    out["x5_rv_5d"] = r1.rolling(week).std()
    out["x5_dist_5d_high"] = np.log(g["close"] / g["high"].rolling(week).max())
    return out[CROSS_FROM_5M]


def _from_1m(g: pd.DataFrame) -> pd.DataFrame:
    lc = np.log(g["close"])
    r1 = lc.diff()
    vol = g["volume"]
    out = pd.DataFrame(index=g.index)
    out["x1_ret_1bar"] = r1
    out["x1_rv_5m"] = r1.rolling(5).std()
    out["x1_rv_15m"] = r1.rolling(15).std()
    out["x1_zero_vol_frac_15m"] = (vol == 0).astype(float).rolling(15).mean()
    hi5, lo5 = g["high"].rolling(5).max(), g["low"].rolling(5).min()
    out["x1_close_loc_5m"] = ((g["close"] - lo5) / (hi5 - lo5).replace(0, np.nan)).fillna(0.5).where(hi5.notna())
    v5 = vol.rolling(5).sum()
    out["x1_signed_vol_5m"] = ((np.sign(r1).fillna(0) * vol).rolling(5).sum() / v5.replace(0, np.nan)).fillna(0.0).where(v5.notna())
    return out[CROSS_FROM_1M]


def cross_features(main: pd.DataFrame, main_interval: str, other_raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cross-interval features aligned to the rows of `main` (needs `t_end` and `date` columns)."""
    other = "5m" if main_interval == "1m" else "1m"
    raw = load_bars(other) if other_raw is None else other_raw
    og = to_session_grid(raw, other).sort_index()
    feats = _from_5m(og) if other == "5m" else _from_1m(og)
    feats = feats.assign(t_end=og["t_end"].values).sort_values("t_end")
    left = pd.DataFrame({"t_end": main["t_end"].values, "_row": np.arange(len(main))}).sort_values("t_end")
    joined = pd.merge_asof(left, feats, on="t_end", direction="backward", allow_exact_matches=True)
    # Rows earlier than the first bar of the other interval (or outside its date range) stay NaN.
    other_days = set(og["date"])
    joined.loc[~np.isin(main["date"].values[joined["_row"].values], list(other_days)), feats.columns.drop("t_end")] = np.nan
    joined = joined.sort_values("_row")
    cols = CROSS_FROM_5M if other == "5m" else CROSS_FROM_1M
    return pd.DataFrame(joined[cols].values, index=main.index, columns=cols)
