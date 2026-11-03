"""Features for both rounds. Every value uses only prices known when the forecast is made.

Returns are in basis points (1 bp = 0.01%). Features come in groups so the interval
comparison can switch them on and off:

  base    the stock's own daily history (+ this morning, for the afternoon round)
  detail  needs intraday bars; depends on the interval (1m ... 1h)
  market  SET50 index: same-day moves of the whole market
  world   S&P 500, Nikkei 225, Hang Seng moves since the last Thai close
  extra   added after the comparison (see improve.py): E-mini S&P futures and USD/THB
          moves since the Thai close, SET50 futures (move after the spot close, basis
          change), signed-volume imbalance, morning return scaled by volatility

Prices in the daily table are adjusted for dividends before the features are made, so
an XD day does not look like a crash (ADVANC dropped 23 baht on 2026-02-27, the day it
went XD for 27.41 baht).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_session.config import TARGET_SCALE

HIST = ["ret_1d", "ret_5d", "ret_20d", "morn_ret", "aft_ret", "gap", "range_1d", "close_loc",
        "vol_ratio", "vola_20", "rsi_14", "ma_dist_5", "ma_dist_20", "dist_high_20"]
MORNING = ["gap_today", "morn_ret_today", "morn_oc", "morn_range", "morn_loc", "morn_vol_ratio"]
DETAIL_MORNING = ["last_bar_ret", "last30_ret", "first_hour_ret", "m_vwap_dist", "m_rv"]
DETAIL_DAY = ["d_vwap_dist", "d_rv", "pre_close_ret", "d_last30_ret"]
MKT_HIST = ["mkt_ret_1d", "mkt_ret_5d", "mkt_aft_ret", "rel_ret_1d"]
MKT_MORNING = ["mkt_morn_ret_today", "mkt_morn_oc", "mkt_last30_ret", "rel_morn"]
WORLD_MORNING_ROUND = ["spx_ovn", "nk_ovn"]
WORLD_AFTERNOON_ROUND = ["spx_since", "nk_since", "hsi_since"]
EXTRA_MORNING = ["es_ovn", "thb_ovn", "hsi_ovn", "fut_late", "d_imb"]
EXTRA_AFTERNOON = ["es_since", "thb_since", "fut_basis_chg", "m_imb", "morn_ret_z"]

GROUPS = {
    "morning": {"base": HIST + ["dow"], "detail": DETAIL_DAY, "market": MKT_HIST, "world": WORLD_MORNING_ROUND,
                "extra": EXTRA_MORNING},
    "afternoon": {"base": ["h_" + f for f in HIST] + MORNING + ["dow"], "detail": DETAIL_MORNING,
                  "market": MKT_MORNING, "world": WORLD_AFTERNOON_ROUND, "extra": EXTRA_AFTERNOON},
}
ALL_GROUPS = ("base", "detail", "market", "world")  # what compare.py tested; "extra" came later


def feature_list(round_name: str, groups=ALL_GROUPS) -> list:
    return [f for g in groups for f in GROUPS[round_name][g]]


def bps(a, b):
    return (np.asarray(a, dtype=float) / np.asarray(b, dtype=float) - 1.0) * TARGET_SCALE


def _loc(x, lo, hi):
    """Where x sits between lo and hi (0 = low, 1 = high, 0.5 when the range is zero)."""
    rng = hi - lo
    return ((x - lo) / rng.where(rng > 0)).fillna(0.5)


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def adjust_for_dividends(day: pd.DataFrame, divs: pd.Series):
    """Back-adjust prices: every day before an ex-date is scaled by (1 - dividend / close
    before the ex-date), the usual total-return adjustment. divs: amount indexed by ex-date.
    Returns the adjusted table and the factor applied to each day."""
    price_cols = ["open", "m_close", "m_high", "m_low", "close", "high", "low"]
    factor = pd.Series(1.0, index=day.index)
    for ex, amount in divs.items():
        before = day.index[day.index < ex]
        if len(before) == 0 or ex > day.index.max():
            continue
        f = 1.0 - amount / day.loc[before[-1], "close"]
        factor[day.index < ex] *= f
    out = day.copy()
    out[price_cols] = out[price_cols].mul(factor, axis=0)
    return out, factor


def history_features(day: pd.DataFrame) -> pd.DataFrame:
    """Features as of the close of each day (row d uses days <= d only)."""
    c, prev = day["close"], day["close"].shift(1)
    f = pd.DataFrame(index=day.index)
    f["ret_1d"] = bps(c, prev)
    f["ret_5d"] = bps(c, c.shift(5))
    f["ret_20d"] = bps(c, c.shift(20))
    f["morn_ret"] = bps(day["m_close"], prev)
    f["aft_ret"] = bps(c, day["m_close"])
    f["gap"] = bps(day["open"], prev)
    f["range_1d"] = bps(day["high"], day["low"])
    f["close_loc"] = _loc(c, day["low"], day["high"])
    f["vol_ratio"] = day["vol"] / day["vol"].rolling(20).mean()
    f["vola_20"] = f["ret_1d"].rolling(20).std()
    f["rsi_14"] = _rsi(c)
    f["ma_dist_5"] = bps(c, c.rolling(5).mean())
    f["ma_dist_20"] = bps(c, c.rolling(20).mean())
    f["dist_high_20"] = bps(c, c.rolling(20).max())
    return f[HIST]


def morning_features(day: pd.DataFrame) -> pd.DataFrame:
    """Features of day d's morning session (known at 12:30 of day d)."""
    prev = day["close"].shift(1)
    mc = day["m_close"]
    f = pd.DataFrame(index=day.index)
    f["gap_today"] = bps(day["open"], prev)
    f["morn_ret_today"] = bps(mc, prev)
    f["morn_oc"] = bps(mc, day["open"])
    f["morn_range"] = bps(day["m_high"], day["m_low"])
    f["morn_loc"] = _loc(mc, day["m_low"], day["m_high"])
    f["morn_vol_ratio"] = day["m_vol"] / day["m_vol"].shift(1).rolling(20).mean()
    return f[MORNING]


def detail_morning_features(det: pd.DataFrame, prev_close: pd.Series) -> pd.DataFrame:
    """prev_close: yesterday's (dividend-adjusted) close aligned to det's dates, scaled to
    today's unadjusted prices so the ratio with an unadjusted intraday price is right."""
    f = pd.DataFrame(index=det.index)
    mc = det["x_m_close"]
    f["last_bar_ret"] = bps(mc, det["x_m_last_open"])
    f["last30_ret"] = bps(mc, det["x_p1200"])
    f["first_hour_ret"] = bps(det["x_p1100"], prev_close.reindex(det.index))
    f["m_vwap_dist"] = bps(mc, det["x_m_vwap"])
    f["m_rv"] = det["x_m_rv"]
    return f[DETAIL_MORNING]


def detail_day_features(det: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=det.index)
    c = det["x_close"]
    f["d_vwap_dist"] = bps(c, det["x_d_vwap"])
    f["d_rv"] = det["x_d_rv"]
    f["pre_close_ret"] = bps(c, det["x_p1630"])
    f["d_last30_ret"] = bps(c, det["x_p1600"])
    return f[DETAIL_DAY]


def market_history_features(mkt_day: pd.DataFrame, stock_hist: pd.DataFrame) -> pd.DataFrame:
    c, prev = mkt_day["close"], mkt_day["close"].shift(1)
    f = pd.DataFrame(index=mkt_day.index)
    f["mkt_ret_1d"] = bps(c, prev)
    f["mkt_ret_5d"] = bps(c, c.shift(5))
    f["mkt_aft_ret"] = bps(c, mkt_day["m_close"])
    f = f.reindex(stock_hist.index)
    f["rel_ret_1d"] = stock_hist["ret_1d"] - f["mkt_ret_1d"]
    return f[MKT_HIST]


def market_morning_features(mkt_day: pd.DataFrame, mkt_det: pd.DataFrame, stock_morning: pd.DataFrame) -> pd.DataFrame:
    prev = mkt_day["close"].shift(1)
    f = pd.DataFrame(index=mkt_day.index)
    f["mkt_morn_ret_today"] = bps(mkt_day["m_close"], prev)
    f["mkt_morn_oc"] = bps(mkt_day["m_close"], mkt_day["open"])
    f["mkt_last30_ret"] = bps(mkt_det["x_m_close"].reindex(f.index), mkt_det["x_p1200"].reindex(f.index))
    f = f.reindex(stock_morning.index)
    f["rel_morn"] = stock_morning["morn_ret_today"] - f["mkt_morn_ret_today"]
    return f[MKT_MORNING]


def price_at(bars: pd.DataFrame, cuts) -> np.ndarray:
    """Close of the last bar that ended by each cut time (NaN before the first bar)."""
    if len(bars) == 0:
        return np.full(len(pd.DatetimeIndex(cuts)), np.nan)
    ends = bars["end"].values
    cuts = pd.DatetimeIndex(cuts).tz_convert(bars["end"].dt.tz).values
    pos = np.searchsorted(ends, cuts, side="right") - 1
    out = bars["close"].values[np.clip(pos, 0, None)].astype(float)
    out[pos < 0] = np.nan
    return out


def signed_volume_imbalance(bars: pd.DataFrame, morning_only: bool) -> pd.Series:
    """Volume of up bars minus down bars over total volume, per day. A bar-level proxy for
    order imbalance (Chordia and Subrahmanyam 2004); tick data with buyer/seller side is
    not available."""
    b = bars[bars.index.strftime("%H:%M") < "12:30"] if morning_only else bars
    sign = np.sign(b["close"] - b["open"])
    date = pd.to_datetime(b.index.date)
    num = (sign * b["volume"]).groupby(date).sum()
    den = b["volume"].groupby(date).sum()
    return num / den.where(den > 0)


def roll_day(days: pd.DatetimeIndex) -> np.ndarray:
    """True on the first trading day after a SET50 futures expiry (last trading day of
    Mar/Jun/Sep/Dec), when the continuous contract switches and its price jumps."""
    prev = days.to_series().shift(1)
    return ((prev.dt.month.isin([3, 6, 9, 12])) & (prev.dt.month != days.month)).values
