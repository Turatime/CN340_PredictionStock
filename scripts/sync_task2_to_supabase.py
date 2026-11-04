"""Upsert the Task 2 forecasts into Supabase (table task2_predictions, see supabase/migrations/0002).

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python scripts/sync_task2_to_supabase.py [--dry-run]

Reads kbank_intraday/results/blind_test/<ticker>_<date>_<session>.json (written by predict.py),
adds the answer of the model named in kbank_intraday/blind_config.json ("submit"; null = none yet)
and, once the session is over, the open, the close and whether it closed up, taken from
kbank_intraday/data/<ticker>_5m.csv. Same HTTP approach as scripts/sync_to_supabase.py.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
KB = REPO / "kbank_intraday"
LOG_DIR = KB / "results" / "blind_test"
TABLE = "task2_predictions"
# bar START times in minutes (Bangkok): first and last bar of each session
SESSION_BARS = {"morning": (595, 745), "afternoon": (835, 995)}
MODELS = ["logreg", "ann", "cnn"]
DEADLINE = {"morning": "09:30", "afternoon": "13:00"}   # Bangkok time on the target date


def late_note(created_utc: str, date: str, session: str):
    """A forecast made after its deadline was not a real submission: mark it as a replay."""
    made = pd.Timestamp(created_utc).tz_convert("Asia/Bangkok")
    if made > pd.Timestamp(f"{date} {DEADLINE[session]}", tz="Asia/Bangkok"):
        return f"replay: made {made:%Y-%m-%d %H:%M} after the {DEADLINE[session]} deadline; not sent"
    return None


def session_result(ticker: str, date: str, session: str):
    path = KB / "data" / f"{ticker}_5m.csv"
    if not path.exists():
        return None, None
    d = pd.read_csv(path)
    t = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Bangkok")
    hm = t.dt.hour * 60 + t.dt.minute
    day = t.dt.strftime("%Y-%m-%d")
    first, last = SESSION_BARS[session]
    o = d[(day == date) & (hm == first)]
    c = d[(day == date) & (hm == last)]
    if o.empty or c.empty:
        return None, None
    return float(o["open"].iloc[0]), float(c["close"].iloc[0])


def build_rows() -> list[dict]:
    cfg = json.loads((KB / "blind_config.json").read_text())
    submit = cfg.get("submit")
    rows = []
    for f in sorted(LOG_DIR.glob("*.json")):
        j = json.loads(f.read_text())
        m = j["models"]
        o, c = session_result(j["ticker"], j["date"], j["session"])
        answer = None if submit is None else bool(m[submit]["pred_up"])
        row = {
            "ticker": j["ticker"], "target_date": j["date"], "session": j["session"],
            "made_at": j["created_utc"], "n_train": j.get("n_train"),
            "train_share_up": j.get("train_share_up"),
            "submit_model": submit, "answer_up": answer,
            "session_open": o, "session_close": c, "actual_up": None if o is None else c > o,
            "note": late_note(j["created_utc"], j["date"], j["session"]),
        }
        for k in MODELS:
            row[f"p_{k}"] = round(m[k]["prob_up"], 4)
            row[f"up_{k}"] = bool(m[k]["pred_up"])
        rows.append(row)
    return rows


def upsert(rows: list[dict], url: str, key: str) -> None:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/rest/v1/{TABLE}?on_conflict=ticker,target_date,session",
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
    rows = build_rows() if LOG_DIR.exists() else []
    if not rows:
        print("no Task 2 forecasts yet; nothing to sync")
        return 0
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
