"""Candlestick pictures for the CNN, drawn from 5-minute bars (Jiang, Kelly, Xiu 2023).

Each bar is 3 pixels wide (open tick, high-low line, close tick), the picture is 32 pixels high
with volume in the bottom fifth, the newest bar is at the right. A picture shows one session
only: it never joins the morning to the afternoon, or one day to the next.

  afternoon  pictures at 10:30, 10:35 .. 12:30 of the day; target = close of that day
  morning    pictures at 14:30, 14:35 .. 17:00 of the day before; target = next morning close

Only the last picture of a day is the real forecast; the earlier ones are extra training rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import MORNING_END, TICKER, TZ
from ..ml.data import load_bars
from ..ml.rows import build_rows

H = 32
TIMES = {"afternoon": ("10:30", "12:30"), "morning": ("14:30", "17:00")}


def candle_image(win: pd.DataFrame, n_bars: int) -> np.ndarray:
    """H x (3 * n_bars) picture, 1 = ink."""
    img = np.zeros((H, 3 * n_bars), dtype=np.uint8)
    if len(win) == 0:
        return img
    win = win.iloc[-n_bars:]
    price_h = H - H // 5 - 1
    lo, hi = win["low"].min(), win["high"].max()
    span = hi - lo if hi > lo else 1.0
    row = lambda p: price_h - 1 - int(round((p - lo) / span * (price_h - 1)))  # noqa: E731
    vmax = win["volume"].max() or 1.0
    start = n_bars - len(win)
    for i, b in enumerate(win.itertuples()):
        x = 3 * (start + i)
        img[row(b.high):row(b.low) + 1, x + 1] = 1
        img[row(b.open), x] = 1
        img[row(b.close), x + 2] = 1
        v = int(round(b.volume / vmax * (H // 5)))
        if v:
            img[H - v:, x + 1] = 1
    return img


def bars_in_image(images) -> np.ndarray:
    """Number of bars drawn in each picture."""
    return np.asarray(images)[:, :, 1::3].any(axis=1).sum(axis=1)


def session_window(day_bars: pd.DataFrame, t: pd.Timestamp, n_bars: int) -> pd.DataFrame:
    """Last n_bars bars that had ended by t, from the session of the last one."""
    done = day_bars[day_bars["end"] <= t]
    if done.empty:
        return done
    morning = done.index.strftime("%H:%M") < MORNING_END
    return (done[morning] if morning[-1] else done[~morning]).iloc[-n_bars:]


def build(round_name: str, n_bars: int = 30, bars: pd.DataFrame | None = None, rows: pd.DataFrame | None = None):
    """(meta, images): one row of meta per picture. `forecast` marks the picture a live run would use."""
    bars = load_bars(TICKER, "5m") if bars is None else bars
    rows = (build_rows(round_name) if rows is None else rows).dropna(subset=["y_price"])
    by_day = {pd.Timestamp(d): g for d, g in bars.groupby(bars.index.date)}
    first, last = (pd.Timedelta(x + ":00") for x in TIMES[round_name])
    meta, images = [], []
    for r in rows.itertuples():
        day = pd.Timestamp(r.date if round_name == "afternoon" else r.feature_date)
        if day not in by_day:
            continue
        seen = set()
        for t in pd.timedelta_range(first, last, freq="5min"):
            win = session_window(by_day[day], (day + t).tz_localize(TZ), n_bars)
            if win.empty or win.index[-1] in seen:
                continue
            seen.add(win.index[-1])
            meta.append({"date": pd.Timestamp(r.date), "t": t, "last_start": win.index[-1],
                         "price_t": float(win["close"].iloc[-1]), "base": float(r.close), "xd": float(r.xd_amount),
                         "y_price": float(r.y_price)})
            images.append(candle_image(win, n_bars))
    meta = pd.DataFrame(meta)
    meta["y_bps"] = (meta["y_price"] / (meta["price_t"] - meta["xd"]) - 1.0) * 1e4
    in_morning = meta["last_start"].map(lambda s: s.strftime("%H:%M")) < MORNING_END
    is_last = meta.groupby("date")["t"].transform("max") == meta["t"]
    meta["forecast"] = is_last & (in_morning if round_name == "afternoon" else ~in_morning)
    return meta, np.stack(images)


def forecast_image(round_name: str, bars: pd.DataFrame, target: pd.Timestamp, asof: pd.Timestamp, n_bars: int = 30):
    """Picture of a live run, or None when the session it needs is not complete yet."""
    day_of = bars.index.normalize().tz_localize(None)
    if round_name == "morning":
        past = day_of[day_of < target]
        if len(past) == 0:
            return None
        day = past[-1]
    else:
        day = target
    t = min(asof, (day + pd.Timedelta(TIMES[round_name][1] + ":00")).tz_localize(TZ))
    win = session_window(bars[day_of == day], t, n_bars)
    if win.empty:
        return None
    hm = win.index[-1].strftime("%H:%M")
    complete = hm >= "16:30" if round_name == "morning" else "12:15" <= hm < MORNING_END
    return candle_image(win, n_bars) if complete else None
