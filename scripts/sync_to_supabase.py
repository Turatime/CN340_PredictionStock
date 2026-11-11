"""Upsert the Task 1 forecasts into Supabase (table task1_predictions, see supabase/migrations/0001).

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python scripts/sync_to_supabase.py [--dry-run]

Reads advanc/ml/task1_session/results/live/predictions.csv (predict.py appends one row per run;
the last row of each date + round wins) and fills actual_price / abs_error from data/ADVANC_1h.csv
once the round's target is known:
    morning   -> the last price before 12:30  (the morning close)
    afternoon -> the official close of the day
KBANK Task 1 (naive, scripts/kbank_task1_naive.py) is read from kbank/task1_live/predictions.csv and filled
from kbank_intraday/data/KBANK_5m.csv in the same way (morning close = the last 5m bar before 12:30, close of
the day = the last bar).
Standard library for the HTTP part, so the workflow needs nothing beyond requirements.txt.
Exits 1 if the upload fails, so the workflow shows red.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from advanc.ml.task1_session.config import TICKER  # noqa: E402
from advanc.ml.task1_session.data.daily import daily_table, load_bars  # noqa: E402

LOG = REPO / "advanc" / "ml" / "task1_session" / "results" / "live" / "predictions.csv"
TABLE = "task1_predictions"
KBANK_LOG = REPO / "kbank" / "task1_live" / "predictions.csv"
KBANK_5M = REPO / "kbank_intraday" / "data" / "KBANK_5m.csv"


def kbank_actuals() -> pd.DataFrame:
    """Morning close and close of the day per date from the 5m bars (index: date string; m_close, close)."""
    d = pd.read_csv(KBANK_5M)
    t = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Bangkok")
    d["day"], d["hm"] = t.dt.strftime("%Y-%m-%d"), t.dt.strftime("%H:%M")
    out = {}
    for day, g in d.groupby("day"):
        am, hms = g[g["hm"] < "12:30"], set(g["hm"])
        # a price counts as known only once its closing bar is in the data (no half-finished morning or day)
        out[day] = {"m_close": float(am["close"].iloc[-1]) if "12:25" in hms else float("nan"),
                    "close": float(g["close"].iloc[-1]) if "16:35" in hms else float("nan")}
    return pd.DataFrame.from_dict(out, orient="index")


def build_rows() -> list[dict]:
    """ADVANC rows plus KBANK Task 1 rows when the KBANK log exists."""
    actual = daily_table(load_bars(TICKER, "1h"))  # index: date; columns m_close, close, ...
    actual.index = pd.to_datetime(actual.index).strftime("%Y-%m-%d")
    rows = _rows(TICKER, LOG, actual) if LOG.exists() else []
    if KBANK_LOG.exists():
        rows += _rows("KBANK", KBANK_LOG, kbank_actuals())
    return rows


def _rows(ticker: str, log_path: Path, actual: pd.DataFrame) -> list[dict]:
    log = pd.read_csv(log_path)
    log = log.sort_values("made_at").drop_duplicates(["target_date", "round"], keep="last")
    rows = []
    for r in log.itertuples():
        col = "m_close" if r.round == "morning" else "close"
        got = actual[col].get(r.target_date)
        got = None if got is None or pd.isna(got) else float(got)
        rows.append({
            "ticker": ticker,
            "target_date": r.target_date,
            "round": r.round,
            "made_at": pd.Timestamp(r.made_at).isoformat(),
            "base": float(r.base),
            "steps": int(r.steps),
            "predicted_price": float(r.price),
            "method": r.method,
            "note": None if pd.isna(r.note) or r.note == "" else str(r.note),
            "actual_price": got,
            "abs_error": None if got is None else round(abs(got - float(r.price)), 4),
        })
    return rows


def upsert(rows: list[dict], url: str, key: str) -> None:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/rest/v1/{TABLE}?on_conflict=ticker,target_date,round",
        data=json.dumps(rows).encode(),
        headers={"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "Prefer": "resolution=merge-duplicates,return=minimal"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            print(f"upserted {len(rows)} rows into {TABLE} (HTTP {resp.status})")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Supabase rejected the upload ({e.code}): {e.read().decode()}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print the rows, upload nothing")
    args = ap.parse_args(argv)
    if not LOG.exists() and not KBANK_LOG.exists():
        print(f"no forecasts yet ({LOG.relative_to(REPO)} is missing); nothing to sync")
        return 0
    rows = build_rows()
    if args.dry_run:
        print(json.dumps(rows, indent=2))
        return 0
    url, key = os.environ.get("SUPABASE_URL", ""), os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not url or not key:
        raise SystemExit("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set")
    upsert(rows, url, key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
