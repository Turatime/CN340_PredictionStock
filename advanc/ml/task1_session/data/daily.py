"""Turn 1-hour bars into one row per trading day with morning and full-day prices.

The 1h bar stamped 12:00 covers 12:00-12:30, so its close is the morning-session
close (matches the last 5m bar before 12:30 on all 80 overlapping days). The last
bar of the day (16:00) includes the closing auction, so its close is the official
close (matches the 5m data on 79 of 80 days).
"""
from __future__ import annotations

import pandas as pd

from advanc.ml.task1_session.config import DATA_DIR, MORNING_LAST_BAR, TICKER, TZ

DAY_COLUMNS = ["open", "m_close", "m_high", "m_low", "m_vol", "m_last_open",
               "close", "high", "low", "vol"]


def load_hourly(ticker: str = TICKER, data_dir=DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_dir / f"{ticker}_1h.csv")
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_convert(TZ)
    return df.set_index("datetime").sort_index()


def daily_table(bars: pd.DataFrame, partial_last_day: bool = False) -> pd.DataFrame:
    """One row per date. With partial_last_day=True the last date may stop after the
    morning session (live afternoon run): its full-day columns are then NaN."""
    b = bars.copy()
    b["date"] = b.index.date
    b["hm"] = b.index.strftime("%H:%M")
    m = b[b["hm"] <= MORNING_LAST_BAR]
    g, gm = b.groupby("date"), m.groupby("date")
    day = pd.DataFrame({
        "open": gm["open"].first(),
        "m_close": gm["close"].last(),
        "m_high": gm["high"].max(),
        "m_low": gm["low"].min(),
        "m_vol": gm["volume"].sum(),
        "m_last_open": m[m["hm"] == MORNING_LAST_BAR].groupby("date")["open"].last(),
        "close": g["close"].last(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "vol": g["volume"].sum(),
    })
    has_morning_end = day["m_last_open"].notna()
    has_afternoon = b[b["hm"] > MORNING_LAST_BAR].groupby("date").size().reindex(day.index).fillna(0) > 0
    if partial_last_day and len(day) and not has_afternoon.iloc[-1]:
        day.loc[day.index[-1], ["close", "high", "low", "vol"]] = float("nan")
        has_afternoon.iloc[-1] = True  # keep the row; only its morning is used
    day = day[has_morning_end & has_afternoon]
    day.index = pd.to_datetime(day.index)
    day.index.name = "date"
    return day[DAY_COLUMNS]
