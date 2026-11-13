"""Live Task 1 forecast with the CNN, for a stock x round that passes task1_cnn/DECISION.md.

    python -m task1_cnn.predict --ticker KBANK --round afternoon            # run after 12:46
    python -m task1_cnn.predict --ticker KBANK --round morning              # run after the close, before 09:27
    python -m task1_cnn.predict --ticker KBANK --round afternoon --asof "2026-11-12 12:46" --no-fetch

Uses the window W of step A (results/window/full/chosen.json) and the config tuned at the start
of the live period (results/walkforward/choice.json). It fetches the 5m and 1h bars (free feed,
15 minutes late) unless --no-fetch, cuts them at --asof (default now), fits on the W target days
before the target day exactly like one walk-forward block (holdout = last 20%, 3 seeds, lambda
from the holdout), draws the forecast-time image and prints the price to send. Appends a row to
results/live/predictions.csv. If the image is missing it sends naive.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from advanc.ml.task1_session.config import MORNING_END, REPO_ROOT, TZ
from advanc.ml.task1_session.data.daily import load_bars
from task1_cnn import data as D
from task1_cnn import engine as E
from task1_cnn.model import Config, fit_predict
from task1_cnn.walkforward import VARIANTS, parse_w
from task1_ml import core as C

ROOT = Path(__file__).resolve().parent / "results"
LOG = ROOT / "live" / "predictions.csv"
FEED_DELAY_MIN = 15


def settings(ticker: str, round_name: str):
    w = json.loads((ROOT / "window" / "full" / "chosen.json").read_text())[ticker][round_name]["window"]
    path = ROOT / "walkforward" / "choice.json"
    picks = json.loads(path.read_text()) if path.exists() else {}  # before step B: default config
    name = picks.get(f"{ticker} {round_name} live", "default")
    cfg = {c.name(): c for c in VARIANTS}[name]
    return parse_w(w), cfg


def fetch(ticker: str) -> bool:
    script = str(REPO_ROOT / "scripts" / "fetch_intraday.py")
    r = subprocess.run([sys.executable, script, "--tickers", ticker, "--intervals", "5m", "1h",
                        "--drop-forming", str(FEED_DELAY_MIN)])
    return r.returncode == 0


def forecast_image(bars: pd.DataFrame, round_name: str, target: pd.Timestamp, asof: pd.Timestamp, n_bars: int):
    """(image, base, last bar start) at the forecast time, or None if the session is not complete."""
    if round_name == "afternoon":
        day = bars[bars.index.normalize().tz_localize(None) == target]
        t = min(asof, (target + pd.Timedelta(D.GRID["afternoon"][1] + ":00")).tz_localize(TZ))
        win = D.session_window(day, t, n_bars)
        if win.empty or win.index[-1].strftime("%H:%M") >= MORNING_END or win["end"].iloc[-1] < t - pd.Timedelta("10min"):
            return None
    else:
        before = bars[bars.index.normalize().tz_localize(None) < target]
        if before.empty:
            return None
        img_day = before.index[-1].normalize().tz_localize(None)
        day = before[before.index.normalize().tz_localize(None) == img_day]
        t = min(asof, (img_day + pd.Timedelta(D.GRID["morning"][1] + ":00")).tz_localize(TZ))
        win = D.session_window(day, t, n_bars)
        if win.empty or win.index[-1].strftime("%H:%M") < "16:30":
            return None
    from advanc.cnn.task1_session.run import candle_image
    return candle_image(win, n_bars).astype(np.uint8), float(win["close"].iloc[-1]), win.index[-1]


def run(ticker: str, round_name: str, asof: pd.Timestamp, target: pd.Timestamp) -> dict:
    window, cfg = settings(ticker, round_name)
    bars = load_bars(ticker, "5m")
    bars = bars[bars["end"] <= asof]
    got = forecast_image(bars, round_name, target, asof, cfg.n_bars)
    # training rows: every target day before today with a known target (rebuilt, so the newest days are in)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C._rows.cache_clear()
        meta, X = D.build(ticker, round_name, cfg.n_bars, bars=bars)
    keep = (meta["date"] < target).values
    meta, X = meta[keep].reset_index(drop=True), X[keep]
    row = {"made_at": pd.Timestamp.now(tz=TZ).isoformat(), "asof": asof.isoformat(), "ticker": ticker,
           "round": round_name, "target_date": str(target.date()), "window": "all" if window is None else window,
           "config": cfg.name()}
    if got is None:
        base = float(meta.loc[meta["forecast"], "base"].iloc[-1]) if round_name == "morning" else np.nan
        return {**row, "base": base, "move_bps": 0.0, "lam": 0.0, "price": base, "method": "naive-fallback",
                "note": "forecast-time image not complete"}
    img, base, last = got
    dates = meta["date"].values
    fit_d, ho_d = E.split_days(np.unique(dates), target, window)
    clean = meta["xd"].values == 0
    fc = meta["forecast"].values
    if cfg.train_on == "full":
        clean = clean & (E.bars_in_image(X) == cfg.n_bars)
    elif cfg.train_on == "forecast":
        clean = clean & fc
    tr, ho = np.isin(dates, fit_d) & clean, np.isin(dates, ho_d) & clean
    ho_fc = np.isin(dates, ho_d) & fc
    y = meta["y_bps"].values
    p_ho, p_now = [], []
    for s in E.SEEDS:
        (a, b), _ = fit_predict(cfg, X[tr], y[tr], X[ho], y[ho], [X[ho_fc], img[None]], s)
        p_ho.append(a)
        p_now.append(b[0])
    h = meta[ho_fc]
    lam = C.pick_lambda(h["y_price"].values, h["base"].values, h["base"].values * np.mean(p_ho, axis=0) / 1e4)
    move_bps = float(np.mean(p_now))
    price = float(C.round_to_tick(np.array([base + lam * base * move_bps / 1e4]))[0])
    return {**row, "base": base, "move_bps": move_bps, "lam": lam, "price": price, "method": "cnn",
            "note": f"image ends with the bar of {last:%Y-%m-%d %H:%M}; fit {len(fit_d)} days, holdout {len(ho_d)}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticker", required=True, choices=list(C.TICKERS))
    ap.add_argument("--round", required=True, choices=list(C.ROUNDS))
    ap.add_argument("--asof", default=None, help="ISO time in Bangkok; default now")
    ap.add_argument("--target", default=None, help="target trading day; default the date of --asof")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(4)
    asof = pd.Timestamp(a.asof).tz_localize(TZ) if a.asof else pd.Timestamp.now(tz=TZ)
    target = pd.Timestamp(a.target) if a.target else asof.normalize().tz_localize(None)
    if not a.no_fetch and not fetch(a.ticker):
        print("fetch failed; using the bars already on disk", file=sys.stderr)
    t0 = time.time()
    out = run(a.ticker, a.round, asof, target)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([out]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(f"{a.ticker} {a.round} {out['target_date']}: {out['price']:.2f} (base {out['base']:.2f}, "
          f"move {out['move_bps']:+.1f} bps x lambda {out['lam']}, {out['method']}, {time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
