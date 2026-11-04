"""Upsert the Task 1 forecasts into Supabase (table task1_predictions, see supabase/migrations/0001).

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python scripts/sync_to_supabase.py [--dry-run]

Reads advanc/ml/task1_session/results/live/predictions.csv (predict.py appends one row per run;
the last row of each date + round wins) and fills actual_price / abs_error from data/ADVANC_1h.csv
once the round's target is known:
    morning   -> the last price before 12:30  (the morning close)
    afternoon -> the official close of the day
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


def build_rows() -> list[dict]:
    log = pd.read_csv(LOG)
    log = log.sort_values("made_at").drop_duplicates(["target_date", "round"], keep="last")
    actual = daily_table(load_bars(TICKER, "1h"))  # index: date; columns m_close, close, ...
    actual.index = pd.to_datetime(actual.index).strftime("%Y-%m-%d")
    rows = []
    for r in log.itertuples():
        col = "m_close" if r.round == "morning" else "close"
        got = actual[col].get(r.target_date)
        got = None if got is None or pd.isna(got) else float(got)
        rows.append({
            "ticker": TICKER,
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
    if not LOG.exists():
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
