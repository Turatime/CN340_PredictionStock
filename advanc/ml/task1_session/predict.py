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
import time
import warnings

import numpy as np
import pandas as pd

from advanc.ml.task1_session import finalists as F
from advanc.ml.task1_session.config import AFTERNOON_CUTOFF, REPO_ROOT, RESULTS_DIR, TICKER, TZ
from advanc.ml.task1_session.data.daily import INTERVAL_MIN, load_bars
from advanc.ml.task1_session.data.dataset import afternoon_rows, load_sources, morning_rows
from advanc.ml.task1_session.evaluation.extra import tick_size

CONFIG = RESULTS_DIR / "live" / "config.json"
LOG = RESULTS_DIR / "live" / "predictions.csv"
# feature prefix -> TradingView symbol (1h bars); ADVANC itself is always fetched
SOURCE_OF = [("mkt_", "SET:SET50"), ("rel_", "SET:SET50"), ("fut_basis_chg", "SET:SET50"), ("spx_", "SP:SPX"),
             ("nk_", "TVC:NI225"), ("hsi_", "TVC:HSI"), ("es_", "CME_MINI:ES1!"), ("thb_", "FX_IDC:USDTHB"),
             ("fut_", "TFEX:S501!")]
FEED_DELAY_MIN = 15
# live runs start once the last bar the round needs is out, and fall back to naive at the deadline
WINDOW = {"morning": ("09:16", "09:27"), "afternoon": ("12:46", "12:57")}


class MissingFeatures(Exception):
    """The live row has a NaN feature (for example no Hang Seng bars on a Hong Kong holiday)."""


def members(cfg: dict) -> list:
    return cfg["members"] if cfg["method"] == "average" else [cfg]


def needed_sources(cfg: dict) -> dict:
    """TradingView symbol -> intervals the config's features read."""
    if cfg["method"] == "naive":
        return {TICKER: ["1h"]}
    feats = [f for m in members(cfg) for f in m["features"]]
    out = {TICKER: sorted({"1h"} | {m["interval"] for m in members(cfg)})}
    for prefix, sym in SOURCE_OF:
        if any(f.startswith(prefix) for f in feats):
            out.setdefault(sym, ["1h"])
    return out


def fetch(cfg: dict, only: list | None = None) -> list:
    """Fetch every needed source (or only those in `only`), each on its own; returns the
    ones that failed."""
    script = str(REPO_ROOT / "scripts" / "fetch_intraday.py")
    failed = []
    for sym, ivs in needed_sources(cfg).items():
        if only is not None and sym not in only:
            continue
        r = subprocess.run([sys.executable, script, "--tickers", sym, "--intervals", *ivs,
                            "--drop-forming", str(FEED_DELAY_MIN)])
        if r.returncode != 0:
            failed.append(sym)
    return failed


def ready(round_name: str, cfg: dict, target: pd.Timestamp, asof: pd.Timestamp) -> tuple:
    """Are the ADVANC bars the round needs there? Afternoon: the last morning bar (ending
    12:30) of the target day in every interval used. Morning: the closing bar of the day before."""
    for iv in needed_sources(cfg)[TICKER]:
        b = load_bars(TICKER, iv)
        b = b[b.index < asof]
        hm = b.index.strftime("%H:%M")
        step = pd.Timedelta(minutes=INTERVAL_MIN[iv])
        if round_name == "afternoon":
            day = b[(b.index.normalize().tz_localize(None) == target) & (hm < "12:30")]
            need = target + pd.Timedelta("12:30:00") - step
            if day.empty or day.index[-1].tz_localize(None) < need:
                return False, f"{TICKER} {iv}: the bar ending 12:30 on {target.date()} is not in the data yet"
        else:
            before = b[b.index.normalize().tz_localize(None) < target]
            if before.empty:
                return False, f"{TICKER} {iv}: no data before {target.date()}"
            last = before.index[-1]
            if last.tz_localize(None) < last.normalize().tz_localize(None) + pd.Timedelta("16:30:00") - step:
                return False, f"{TICKER} {iv}: the closing bar of {last.date()} is not in the data"
    return True, ""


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
        raise MissingFeatures(f"live row has missing features: {live[feats].columns[live[feats].isna().iloc[0]].tolist()}")
    past = rows.iloc[:-1]
    past = past.dropna(subset=["y_price"] + feats).reset_index(drop=True)
    tuned = F.tune(past, feats, m["classifier"])
    q, value = F.fit_shrunk_probs(past, live, feats, m["classifier"], tuned)
    return live, q, value, tuned


def forecast(round_name: str, cfg: dict, asof: pd.Timestamp, target: pd.Timestamp | None = None,
             stale: list | None = None) -> dict:
    """Whole-step price for `target`. Falls back to naive when the needed bars are missing or
    a needed source could not be fetched (`stale`)."""
    stale = stale or []
    asof = pd.Timestamp(asof)
    asof = asof.tz_convert(TZ) if asof.tzinfo else asof.tz_localize(TZ)
    target = pd.Timestamp(target) if target is not None else pd.Timestamp(asof.date())
    if target.dayofweek >= 5:
        raise SystemExit(f"{target.date()} is a weekend")
    if cfg["method"] == "cnn":
        raise SystemExit("the live CNN path is not built (the CNN did not win on val when this was written)")
    ok, note = ready(round_name, cfg, target, asof) if cfg["method"] != "naive" else (True, "")
    def naive_fallback(why: str) -> dict:
        live = rows_at(round_name, "1h", asof, target).iloc[[-1]].reset_index(drop=True)
        base = float(live["close"].iloc[0])
        return {"made_at": asof.isoformat(), "round": round_name, "target_date": str(target.date()), "base": base,
                "steps": 0, "price": base, "method": "naive-fallback", "tuned": "", "note": why}

    if not ok or stale:
        return naive_fallback(note or f"sources not fetched: {', '.join(stale)}")
    if cfg["method"] == "naive":
        live = rows_at(round_name, "1h", asof, target).iloc[[-1]].reset_index(drop=True)
        price, steps, used = float(live["close"].iloc[0]), 0, {}
    else:
        try:
            parts = [member_probs(round_name, m, asof, target) for m in members(cfg)]
        except MissingFeatures as e:  # send naive instead of nothing
            return naive_fallback(str(e))
        live = parts[0][0]
        q = np.mean([p[1] for p in parts], axis=0)
        value = np.mean([p[2] for p in parts], axis=0)
        tau = float(np.median([p[3]["tau"] for p in parts]))
        price = float(F.grid_price(live, q, value, tau)[0])
        steps = int(round((price - float(live["close"].iloc[0])) / tick_size(float(live["close"].iloc[0]))))
        used = [p[3] for p in parts]
    base = float(live["close"].iloc[0])
    return {"made_at": asof.isoformat(), "round": round_name, "target_date": str(target.date()), "base": base,
            "steps": steps, "price": price, "method": cfg["method"], "tuned": json.dumps(used, default=str), "note": ""}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--round", required=True, choices=["morning", "afternoon"])
    ap.add_argument("--asof", default=None, help="ISO time in Bangkok; default now")
    ap.add_argument("--target", default=None, help="target trading day; default the date of --asof")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--replay", action="store_true",
                    help="with --asof: the round was missed and is run afterwards on data cut at --asof; "
                         "the row is marked 'replay' (nothing was sent)")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    cfg = json.loads(CONFIG.read_text())[args.round]
    stale = []
    if args.asof:
        asof = pd.Timestamp(args.asof).tz_localize(TZ)
    else:
        today = pd.Timestamp.now(tz=TZ).normalize()
        start, deadline = (today + pd.Timedelta(t + ":00") for t in WINDOW[args.round])
        target = pd.Timestamp(args.target) if args.target else today.tz_localize(None)
        if pd.Timestamp.now(tz=TZ) < start and not args.no_fetch:
            print(f"waiting until {start:%H:%M} for the last bar (data is {FEED_DELAY_MIN} minutes late)")
            time.sleep(max(0.0, (start - pd.Timestamp.now(tz=TZ)).total_seconds()))
        todo = None  # first pass: every source; later passes: the failed ones and ADVANC
        while not args.no_fetch:
            stale = fetch(cfg, only=todo)
            todo = stale + [TICKER]
            ok, note = ready(args.round, cfg, target, pd.Timestamp.now(tz=TZ))
            if (ok and not stale) or pd.Timestamp.now(tz=TZ) >= deadline:
                break
            print(f"not ready ({note or 'fetch failed: ' + ', '.join(stale)}); trying again in 30 s")
            time.sleep(30)
        asof = pd.Timestamp.now(tz=TZ)
        if asof >= deadline:
            # GitHub started the job after the deadline: cut every source at the round's start time
            # (as live would have) instead of using the bars that exist now, and mark it a replay.
            asof, args.replay = start, True
    out = forecast(args.round, cfg, asof, args.target, stale=stale)
    if args.replay:
        tag = f"replay: run after the deadline on data cut at {asof:%Y-%m-%d %H:%M}; not sent"
        out["note"] = tag if not out.get("note") else f"{tag}; {out['note']}"
    if out["method"] == "naive-fallback":
        print(f"WARNING: sending naive: {out['note']}")
    print(f"{TICKER} {out['round']} {out['target_date']}: {out['price']:.2f} "
          f"(base {out['base']:.2f}, move {out['steps']:+d} steps, {out['method']})")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([out]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
