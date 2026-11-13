"""Candlestick images and targets for the Task 1 CNN (ADVANC and KBANK, both rounds).

One sample = one target day x one time t. The image shows the 5m bars that had ended by t,
only from the session of the last such bar (a picture never joins the morning to the
afternoon across the lunch break, or one day to the next). Bars are drawn with
`advanc.cnn.task1_session.run.candle_image` (Jiang, Kelly, Xiu 2023): 3 pixels per bar
(open, high-low, close), 32 pixels high, volume in the bottom fifth, last bar at the right.

  afternoon  target = close of day d. Times t: every 5 minutes 10:30..12:30 of day d.
  morning    target = morning close of the next day. Times t: every 5 minutes from 14:30 to
             17:00 of day d (the closing auction bar ends 16:40).

The last time of a day is the real forecast time (12:30, or after the close). Only that
image is used to forecast and to score; the earlier ones only add training rows.
Base price, target price and XD amount come from the ML rows (task1_ml.core._rows), so the
CNN is scored on the same numbers as the ML models and naive.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from advanc.cnn.task1_session.run import H, candle_image
from advanc.ml.task1_session.config import MORNING_END, TZ
from advanc.ml.task1_session.data.daily import load_bars
from task1_ml import core as C

INTERVAL = "5m"
GRID = {"afternoon": ("10:30", "12:30"), "morning": ("14:30", "17:00")}
CACHE = Path(__file__).resolve().parent / "cache"


def times(lo: str, hi: str) -> list:
    t, end, out = pd.Timestamp("2000-01-01 " + lo), pd.Timestamp("2000-01-01 " + hi), []
    while t <= end:
        out.append(t.strftime("%H:%M"))
        t += pd.Timedelta(minutes=5)
    return out


def session_window(day_bars: pd.DataFrame, t: pd.Timestamp, n_bars: int) -> pd.DataFrame:
    """Last n_bars bars of the day that had ended by t, from the session of the last one."""
    done = day_bars[day_bars["end"] <= t]
    if done.empty:
        return done
    morning = done.index.strftime("%H:%M") < MORNING_END
    same = done[morning] if morning[-1] else done[~morning]
    return same.iloc[-n_bars:]


def build(ticker: str, round_name: str, n_bars: int = 30, bars: pd.DataFrame | None = None,
          rows: pd.DataFrame | None = None):
    """(meta, images). meta has one row per image: date (target day), image_day, t, last_start, last_end,
    price_t, base (official base of the target day), xd, y_price, y_bps, forecast (True for the
    image at the real forecast time). images: uint8 array (n, 32, 3 * n_bars)."""
    if bars is None:
        bars = load_bars(ticker, INTERVAL)
    if rows is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = C._rows(ticker, round_name)
    rows = rows.dropna(subset=["y_price"])
    by_day = {pd.Timestamp(d): g for d, g in bars.groupby(bars.index.date)}
    grid = times(*GRID[round_name])
    meta, imgs = [], []
    for r in rows.itertuples():
        img_day = pd.Timestamp(r.date if round_name == "afternoon" else r.feature_date)
        g = by_day.get(img_day)
        if g is None:
            continue
        seen = set()
        for hm in grid:
            t = (img_day + pd.Timedelta(hm + ":00")).tz_localize(TZ)
            win = session_window(g, t, n_bars)
            if win.empty or win.index[-1] in seen:
                continue
            seen.add(win.index[-1])
            meta.append({"date": pd.Timestamp(r.date), "image_day": img_day, "t": hm, "last_start": win.index[-1], "last_end": win["end"].iloc[-1],
                         "price_t": float(win["close"].iloc[-1]), "base": float(r.close), "xd": float(r.xd_amount),
                         "y_price": float(r.y_price)})
            imgs.append(candle_image(win, n_bars).astype(np.uint8))
    meta = pd.DataFrame(meta)
    meta["y_bps"] = (meta["y_price"] / (meta["price_t"] - meta["xd"]) - 1.0) * 1e4
    last = meta.groupby("date")["t"].transform("max") == meta["t"]
    # the forecast image is what a live run would have: the last image of the day, if its last bar
    # is from the session just before the forecast (morning session for the afternoon round)
    in_morning = meta["last_start"].map(lambda s: s.strftime("%H:%M")) < MORNING_END
    meta["forecast"] = last & (in_morning if round_name == "afternoon" else ~in_morning)
    images = np.stack(imgs) if imgs else np.zeros((0, H, 3 * n_bars), np.uint8)
    return meta, images


def load(ticker: str, round_name: str, n_bars: int = 30, rebuild: bool = False):
    """build() cached under task1_cnn/cache (not in git)."""
    CACHE.mkdir(exist_ok=True)
    stem = CACHE / f"{ticker}_{round_name}_{n_bars}"
    if not rebuild and stem.with_suffix(".npy").exists() and stem.with_suffix(".pkl").exists():
        return pd.read_pickle(stem.with_suffix(".pkl")), np.load(stem.with_suffix(".npy"), mmap_mode="r")
    meta, images = build(ticker, round_name, n_bars)
    meta.to_pickle(stem.with_suffix(".pkl"))
    np.save(stem.with_suffix(".npy"), images)
    return meta, images


def _rebuild(key):
    meta, _ = load(*key, rebuild=True)
    fc = meta[meta["forecast"]]
    return key, len(meta), meta["date"].nunique(), fc["date"].nunique()


def build_all(n_bars=(30, 15), jobs: int = 8):
    """Rebuild every cache (2 stocks x 2 rounds x n_bars) in parallel."""
    from concurrent.futures import ProcessPoolExecutor
    keys = [(t, r, n) for t in C.TICKERS for r in C.ROUNDS for n in n_bars]
    with ProcessPoolExecutor(jobs) as ex:
        for key, n_img, n_days, n_fc in ex.map(_rebuild, keys):
            print(*key, f"images {n_img}, days {n_days}, days with a forecast image {n_fc}", flush=True)


def periods():
    """(eval days, 5 folds, live days): the same as task1_ml (core.eval_days / make_folds)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frames = [C.load_frame(t, r) for t in C.TICKERS for r in C.ROUNDS]
    days = C.eval_days(frames)
    live = sorted(set.intersection(*[set(f.loc[f["date"] > C.END_DEV, "date"]) for f in frames]))
    return days, C.make_folds(days), [pd.Timestamp(d) for d in live]


if __name__ == "__main__":
    build_all()
