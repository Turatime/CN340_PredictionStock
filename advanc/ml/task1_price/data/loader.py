"""Load raw TradingView bars and turn them into a regular session grid.

The raw CSV has no row for a minute without trades, so "15 rows ahead" would not
mean "15 minutes ahead". `to_session_grid` creates one row per bar slot inside
10:00-12:30 and 14:00-16:30 and fills empty slots with the last traded price
(volume 0).
"""
from __future__ import annotations

import pandas as pd

from advanc.ml.task1_price.config import BAR_MINUTES, DATA_DIR, SESSIONS, TICKER, TZ


def load_bars(interval: str, ticker: str = TICKER) -> pd.DataFrame:
    """Raw bars indexed by bar start time (tz-aware), columns open/high/low/close/volume."""
    path = DATA_DIR / f"{ticker}_{interval}.csv"
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_convert(TZ)
    df = df.set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def _day_context(raw: pd.DataFrame, bar_min: int) -> pd.DataFrame:
    """Per trading day: first open (and when it became known), previous close/open."""
    by_day = raw.groupby(raw.index.date)
    ctx = pd.DataFrame({
        "first_open": by_day["open"].first(),
        "first_open_known": by_day.apply(lambda g: g.index[0]) + pd.Timedelta(minutes=bar_min),
        "day_close": by_day["close"].last(),
    })
    ctx.index = pd.Index(ctx.index, name="date")
    ctx["prev_close"] = ctx["day_close"].shift(1)
    ctx["prev_open"] = ctx["first_open"].shift(1)
    return ctx


def to_session_grid(raw: pd.DataFrame, interval: str) -> pd.DataFrame:
    """One row per regular-session bar slot.

    Columns: open, high, low, close, volume, filled (no trade in this slot),
    date, session, t_end (bar close time = prediction time), day_open,
    prev_close, prev_open.
    """
    bar_min = BAR_MINUTES[interval]
    frames = []
    for day in sorted(set(raw.index.date)):
        for name, start, end in SESSIONS:
            idx = pd.date_range(f"{day} {start}", f"{day} {end}", freq=f"{bar_min}min",
                                inclusive="left", tz=TZ)
            frames.append(pd.DataFrame({"session": name, "date": day}, index=idx))
    grid = pd.concat(frames)
    grid.index.name = "t_start"

    bars = raw.reindex(grid.index)
    grid["filled"] = bars["close"].isna()

    # Last traded close strictly before the slot starts (auction bars included).
    prior = pd.merge_asof(
        pd.DataFrame({"t": grid.index}),
        pd.DataFrame({"t": raw.index, "prior_close": raw["close"].values}),
        on="t", direction="backward", allow_exact_matches=False,
    )["prior_close"].values
    for col in ("open", "high", "low", "close"):
        grid[col] = bars[col].where(~grid["filled"], prior)
    grid["volume"] = bars["volume"].fillna(0.0)

    grid["t_end"] = grid.index + pd.Timedelta(minutes=bar_min)

    ctx = _day_context(raw, bar_min)
    grid = grid.join(ctx[["first_open", "first_open_known", "prev_close", "prev_open"]], on="date")
    # The day open is only usable once the first bar of the day has closed.
    known = grid["first_open_known"] <= grid["t_end"]
    grid["day_open"] = grid["first_open"].where(known, grid["prev_close"])
    grid = grid.drop(columns=["first_open", "first_open_known"])

    return grid.dropna(subset=["close"])
