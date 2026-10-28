"""Turn intraday bars into one row per trading day.

`daily_table` gives the prices both rounds are built on (open, morning close, day
close, high/low/volume). It is always built from 1h bars because they reach back to
2024; on the 80 days where 5m data exists the morning close matches on all 80 days
and the day close on 79 (the last bar includes the closing auction).

`detail_table` gives the parts that depend on how fine the bars are (price at 11:00,
last bar of the morning, VWAP, realized volatility). This is what changes when the
interval changes from 1m to 1h.

A bar is usable at time t only when it has ended by t. The end of a bar is the start
of the next bar of the same day, or start + interval for the last bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_session.config import DATA_DIR, MORNING_END, TICKER, TZ

DAY_COLUMNS = ["open", "m_close", "m_high", "m_low", "m_vol", "close", "high", "low", "vol"]
INTERVAL_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


def load_bars(name: str = TICKER, interval: str = "1h", data_dir=DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_dir / f"{name}_{interval}.csv")
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_convert(TZ)
    df = df.set_index("datetime").sort_index()
    start = df.index.to_series()
    nxt = start.shift(-1)
    full = start + pd.Timedelta(minutes=INTERVAL_MIN[interval])
    same_day = nxt.dt.date == start.dt.date
    df["end"] = full.where(~(same_day & (nxt < full)), nxt)
    return df


def load_hourly(ticker: str = TICKER, data_dir=DATA_DIR) -> pd.DataFrame:
    return load_bars(ticker, "1h", data_dir)


def _split_day(bars: pd.DataFrame):
    b = bars.copy()
    b["date"] = pd.to_datetime(b.index.date)
    b["hm"] = b.index.strftime("%H:%M")
    return b, b[b["hm"] < MORNING_END]


def daily_table(bars: pd.DataFrame, partial_last_day: bool = False) -> pd.DataFrame:
    """One row per date. With partial_last_day=True the last date may stop after the
    morning session (live afternoon run): its full-day columns are then NaN."""
    b, m = _split_day(bars)
    g, gm = b.groupby("date"), m.groupby("date")
    day = pd.DataFrame({
        "open": gm["open"].first(), "m_close": gm["close"].last(), "m_high": gm["high"].max(),
        "m_low": gm["low"].min(), "m_vol": gm["volume"].sum(),
        "close": g["close"].last(), "high": g["high"].max(), "low": g["low"].min(), "vol": g["volume"].sum(),
    })
    has_afternoon = b[b["hm"] >= MORNING_END].groupby("date").size().reindex(day.index).fillna(0) > 0
    if partial_last_day and len(day) and not has_afternoon.iloc[-1]:
        day.loc[day.index[-1], ["close", "high", "low", "vol"]] = np.nan
        has_afternoon.iloc[-1] = True  # keep the row; only its morning is used
    day = day[day["m_close"].notna() & has_afternoon]
    day.index.name = "date"
    return day[DAY_COLUMNS]


def _price_by(b: pd.DataFrame, hm: str) -> pd.Series:
    """Close of the last bar of each day that has ended by hh:mm."""
    cut = b["date"] + pd.to_timedelta(hm + ":00")
    cut = cut.dt.tz_localize(TZ)
    ok = b[b["end"] <= cut]
    return ok.groupby("date")["close"].last()


def _vwap(x: pd.DataFrame) -> pd.Series:
    tp = (x["high"] + x["low"] + x["close"]) / 3
    num = (tp * x["volume"]).groupby(x["date"]).sum()
    den = x["volume"].groupby(x["date"]).sum()
    return num / den.where(den > 0)


def _rv(x: pd.DataFrame) -> pd.Series:
    """Realized volatility in bps: sqrt of the sum of squared bar log returns (first bar from its open)."""
    prev = x.groupby("date")["close"].shift(1).fillna(x["open"])
    r = np.log(x["close"] / prev) * 1e4
    return np.sqrt((r ** 2).groupby(x["date"]).sum())


def detail_table(bars: pd.DataFrame) -> pd.DataFrame:
    b, m = _split_day(bars)
    gm = m.groupby("date")
    det = pd.DataFrame({
        "x_m_close": gm["close"].last(),
        "x_m_last_open": gm["open"].last(),
        "x_p1100": _price_by(b, "11:00"),
        "x_p1200": _price_by(b, "12:00"),
        "x_m_vwap": _vwap(m),
        "x_m_rv": _rv(m),
        "x_close": b.groupby("date")["close"].last(),
        "x_p1600": _price_by(b, "16:00"),
        "x_p1630": _price_by(b, "16:30"),
        "x_d_vwap": _vwap(b),
        "x_d_rv": _rv(b),
    })
    det.index.name = "date"
    return det
