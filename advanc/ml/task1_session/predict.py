"""Daily Task 1 forecast with the frozen config (results/live/config.json).

    python -m advanc.ml.task1_session.predict --round morning     # ~09:15, sent before 09:30
    python -m advanc.ml.task1_session.predict --round afternoon   # ~12:46, sent before 13:00

Fetches the latest bars from TradingView (free feed, 15 minutes late) unless --no-fetch,
cuts every source at --asof (default: now), refits on every earlier day with a known
target (re-tuning as in finalists.py), prints the whole-step price to send and appends it
to results/live/predictions.csv.

The morning base is yesterday's close minus the dividend when today is an XD day:
data/dividends.csv must list an announced XD day before that morning.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

from advanc.ml.task1_session import finalists as F
from advanc.ml.task1_session.config import AFTERNOON_CUTOFF, REPO_ROOT, RESULTS_DIR, TICKER, TZ
from advanc.ml.task1_session.data.dataset import afternoon_rows, load_sources, morning_rows
from advanc.ml.task1_session.evaluation.extra import tick_size

CONFIG = RESULTS_DIR / "live" / "config.json"
LOG = RESULTS_DIR / "live" / "predictions.csv"
SOURCES_1H = ["ADVANC", "SET:SET50", "SP:SPX", "TVC:NI225", "TVC:HSI", "CME_MINI:ES1!", "FX_IDC:USDTHB", "TFEX:S501!"]


def members(cfg: dict) -> list:
    return cfg["members"] if cfg["method"] == "average" else [cfg]


def fetch(cfg: dict) -> None:
    py = sys.executable
    script = str(REPO_ROOT / "scripts" / "fetch_intraday.py")
    subprocess.run([py, script, "--tickers", *SOURCES_1H, "--intervals", "1h"], check=True)
    ivs = sorted({m["interval"] for m in members(cfg)} - {"1h"})
    if ivs:
        subprocess.run([py, script, "--tickers", TICKER, "--intervals", *ivs], check=True)


def rows_at(round_name: str, interval: str, asof: pd.Timestamp, target: pd.Timestamp) -> pd.DataFrame:
    """Every row the sources allow at `asof`; the last one is the live row for `target`."""
    src = load_sources(interval).cut(asof)
    if round_name == "morning":
        rows = morning_rows(src, next_date=target)
    else:
        if asof < (target + pd.Timedelta(AFTERNOON_CUTOFF + ":00")).tz_localize(TZ):
            raise SystemExit(f"the afternoon round needs the morning close: run after {AFTERNOON_CUTOFF}")
        rows = afternoon_rows(src, partial_last_day=True)
    if round_name == "morning" and pd.Timestamp(rows["feature_date"].iloc[-1]) >= target:
        raise SystemExit(f"the data at {asof} already has bars of {target.date()}: the morning round must run "
                         f"before that day's session (or pass --target for the next trading day)")
    if pd.Timestamp(rows["date"].iloc[-1]) != target:
        raise SystemExit(f"no {round_name} row for {target.date()} in the data at {asof} (holiday or missing bars?)")
    return rows.reset_index(drop=True)


def member_probs(round_name: str, m: dict, asof, target):
    feats = m["features"]
    rows = rows_at(round_name, m["interval"], asof, target)
    missing = [c for c in feats if c not in rows.columns]
    if missing:
        raise SystemExit(f"config names features the data cannot build: {missing}")
    live = rows.iloc[[-1]].reset_index(drop=True)
    if live[feats].isna().any(axis=None):
        raise SystemExit(f"live row has missing features: {live[feats].columns[live[feats].isna().iloc[0]].tolist()}")
    past = rows.iloc[:-1]
    past = past.dropna(subset=["y_price"] + feats).reset_index(drop=True)
    tuned = F.tune(past, feats, m["classifier"])
    q, value = F.fit_shrunk_probs(past, live, feats, m["classifier"], tuned)
    return live, q, value, tuned


def forecast(round_name: str, cfg: dict, asof: pd.Timestamp, target: pd.Timestamp | None = None) -> dict:
    asof = pd.Timestamp(asof)
    asof = asof.tz_convert(TZ) if asof.tzinfo else asof.tz_localize(TZ)
    target = pd.Timestamp(target) if target is not None else pd.Timestamp(asof.date())
    if target.dayofweek >= 5:
        raise SystemExit(f"{target.date()} is a weekend")
    if cfg["method"] == "cnn":
        raise SystemExit("the live CNN path is not built (the CNN did not win on val when this was written)")
    if cfg["method"] == "naive":
        live = rows_at(round_name, "1h", asof, target).iloc[[-1]].reset_index(drop=True)
        price, steps, used = float(live["close"].iloc[0]), 0, {}
    else:
        parts = [member_probs(round_name, m, asof, target) for m in members(cfg)]
        live = parts[0][0]
        q = np.mean([p[1] for p in parts], axis=0)
        value = np.mean([p[2] for p in parts], axis=0)
        tau = float(np.median([p[3]["tau"] for p in parts]))
        price = float(F.grid_price(live, q, value, tau)[0])
        steps = int(round((price - float(live["close"].iloc[0])) / tick_size(float(live["close"].iloc[0]))))
        used = [p[3] for p in parts]
    base = float(live["close"].iloc[0])
    return {"made_at": asof.isoformat(), "round": round_name, "target_date": str(target.date()), "base": base,
            "steps": steps, "price": price, "method": cfg["method"], "tuned": json.dumps(used, default=str)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--round", required=True, choices=["morning", "afternoon"])
    ap.add_argument("--asof", default=None, help="ISO time in Bangkok; default now")
    ap.add_argument("--target", default=None, help="target trading day; default the date of --asof")
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    cfg = json.loads(CONFIG.read_text())[args.round]
    if not args.no_fetch:
        fetch(cfg)
    asof = pd.Timestamp(args.asof).tz_localize(TZ) if args.asof else pd.Timestamp.now(tz=TZ)
    out = forecast(args.round, cfg, asof, args.target)
    print(f"{TICKER} {out['round']} {out['target_date']}: {out['price']:.2f} "
          f"(base {out['base']:.2f}, move {out['steps']:+d} steps, {out['method']})")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([out]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
