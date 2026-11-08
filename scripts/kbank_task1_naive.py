"""KBANK Task 1 forecast, naive: the price does not move from the base.

There is no trained KBANK Task 1 model (the development runs recommend naive for every round and the
sealed-test firewall stays shut), so the answer sent is the base price, as the ADVANC fallback does:

    morning    base = the closing price of the previous trading day        (send before 09:30)
    afternoon  base = the morning close, the 12:25 bar of the target day    (send before 13:00)

Only bars that existed at the forecast time are read: nothing of the target day for the morning round, and
nothing after the 12:25 bar for the afternoon round. The row is appended to kbank/task1_live/predictions.csv
(same columns as the ADVANC log) and scripts/sync_to_supabase.py uploads it with the ticker KBANK.

    python scripts/kbank_task1_naive.py --round morning                       # today, bars already in the file
    python scripts/kbank_task1_naive.py --round afternoon --fetch             # refresh the 5m bars first
    python scripts/kbank_task1_naive.py --round morning --target 2026-11-05 --replay   # a missed round, run afterwards

The 5m file is kbank_intraday/data/KBANK_5m.csv, the one Task 2 uses (kbank_intraday/live.py refreshes it).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "kbank_intraday" / "data" / "KBANK_5m.csv"
LOG = REPO / "kbank" / "task1_live" / "predictions.csv"
TZ = "Asia/Bangkok"
LAST_MORNING_BAR = "12:25"     # the 5m bar that ends at 12:30
CLOSE_BAR = "16:35"            # the closing auction print
REPLAY_AT = {"morning": "09:16", "afternoon": "12:46"}
COLUMNS = ["made_at", "round", "target_date", "base", "steps", "price", "method", "tuned", "note"]


def load_bars(path: Path = DATA) -> pd.DataFrame:
    d = pd.read_csv(path)
    t = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert(TZ)
    d["day"], d["hm"] = t.dt.strftime("%Y-%m-%d"), t.dt.strftime("%H:%M")
    return d


def base_price(round_name: str, target: str, bars: pd.DataFrame) -> float:
    """The naive answer for `target`, from the bars that exist at the forecast time. Raises if they are missing."""
    if round_name == "morning":
        earlier = sorted(d for d in bars["day"].unique() if d < target)
        if not earlier:
            raise SystemExit(f"no bars before {target}")
        g = bars[bars["day"] == earlier[-1]]
        if CLOSE_BAR not in set(g["hm"]):
            raise SystemExit(f"the closing bar ({CLOSE_BAR}) of {earlier[-1]} is not in the data yet")
        return float(g[g["hm"] == CLOSE_BAR]["close"].iloc[0])
    g = bars[(bars["day"] == target) & (bars["hm"] <= LAST_MORNING_BAR)]
    if LAST_MORNING_BAR not in set(g["hm"]):
        raise SystemExit(f"the {LAST_MORNING_BAR} bar of {target} is not in the data yet")
    return float(g[g["hm"] == LAST_MORNING_BAR]["close"].iloc[0])


def make_row(round_name: str, target: str, bars: pd.DataFrame, replay: bool, now: pd.Timestamp | None = None) -> dict:
    base = base_price(round_name, target, bars)
    if replay:
        asof = pd.Timestamp(f"{target} {REPLAY_AT[round_name]}", tz=TZ)
        note = f"replay: run after the deadline on data cut at {asof:%Y-%m-%d %H:%M}; not sent"
    else:
        asof, note = now or pd.Timestamp.now(tz=TZ), ""
    return {"made_at": asof.isoformat(), "round": round_name, "target_date": target, "base": base, "steps": 0,
            "price": base, "method": "naive", "tuned": "", "note": note}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--round", required=True, choices=["morning", "afternoon"])
    ap.add_argument("--target", default=None, help="target trading day, default today (Bangkok)")
    ap.add_argument("--replay", action="store_true", help="the round was missed and is run afterwards; the row is marked")
    ap.add_argument("--fetch", action="store_true", help="refresh the 5m bars first (needs network)")
    args = ap.parse_args(argv)
    target = args.target or pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d")
    if pd.Timestamp(target).dayofweek >= 5:
        raise SystemExit(f"{target} is a weekend")
    if args.fetch:
        sys.path.insert(0, str(REPO / "kbank_intraday"))
        import live  # noqa: E402  (kbank_intraday/live.py)
        live.refresh("KBANK", DATA)
    row = make_row(args.round, target, load_bars(), args.replay)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=COLUMNS).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(f"KBANK {row['round']} {row['target_date']}: {row['price']:.2f} (naive, base {row['base']:.2f})"
          + (" [replay]" if args.replay else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
