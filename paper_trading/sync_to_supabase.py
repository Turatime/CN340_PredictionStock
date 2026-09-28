#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
========================================================================================
🔄 SUPABASE REAL-TIME SYNC UTILITY (CN340 MACHINE LEARNING PAPER TRADING)
========================================================================================
Synchronizes local Paper Trading outputs with Supabase Cloud Postgres Database.
- Upserts 'portfolio_state.json' -> 'portfolio_state' table (id=1)
- Upserts rows from 'paper_trading_ledger.csv' -> 'trading_ledger' table (unique: timestamp, ticker, event)
- Upserts rows from 'predictions_next_day.csv' + 'predictions_same_day.csv' -> 'predictions_log' table (unique: timestamp, ticker, task — every run kept)
- Uses pure HTTP REST via standard urllib (zero extra pip dependencies required)
  with fallback to 'supabase-py' if installed.

Environment Variables:
  SUPABASE_URL              : e.g. 'https://xyzcompany.supabase.co'
  SUPABASE_SERVICE_ROLE_KEY : Supabase service_role secret key (allows write/upsert)
========================================================================================
"""

import os
import sys
import json
import urllib.request
import urllib.error
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PORTFOLIO_FILE = BASE_DIR / "paper_trading" / "logs" / "portfolio_state.json"
LEDGER_FILE = BASE_DIR / "paper_trading" / "logs" / "paper_trading_ledger.csv"
PREDICTIONS_FILES = [
    BASE_DIR / "paper_trading" / "logs" / "predictions_next_day.csv",
    BASE_DIR / "paper_trading" / "logs" / "predictions_same_day.csv",
]

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_KEY", "")


def _num(value, default=None, cast=float):
    """Convert a CSV cell to a JSON-safe number (NaN / empty -> default)."""
    if value is None or value == "" or (isinstance(value, float) and pd.isna(value)):
        return default
    return cast(value)


def _bkk_ts(value):
    """Log timestamps are Thai local time without a zone ('2026-09-29 17:00:05'); tag them +07:00
    so Supabase (timestamptz) stores the correct instant instead of assuming UTC."""
    if value is None or value == "" or (isinstance(value, float) and pd.isna(value)):
        return None
    value = str(value).strip()
    if value.endswith("Z") or value[-6:-5] in "+-" and value[-3:-2] == ":":
        return value
    return value.replace(" ", "T", 1) + "+07:00"


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    # Cast to object first: on float columns, where(..., None) would silently keep NaN (invalid JSON)
    return df.astype(object).where(pd.notnull(df), None)


SYNC_FAILURES = []


def post_to_supabase_rest(table: str, data: list, on_conflict: str = None) -> bool:
    """POST to Supabase and remember failed tables so main() can exit non-zero (fails the workflow)."""
    ok = _post_to_supabase_rest(table, data, on_conflict)
    if not ok:
        SYNC_FAILURES.append(table)
    return ok


def _post_to_supabase_rest(table: str, data: list, on_conflict: str = None) -> bool:
    """Sends JSON data to Supabase PostgREST API using standard library."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        print("⚠️ [SYNC WARNING] SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY not configured.")
        print("   Set them in your environment or GitHub Secrets to sync to cloud.")
        return False

    url = f"{SUPABASE_URL}/rest/v1/{table}"
    if on_conflict:
        url += f"?on_conflict={on_conflict}"

    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=minimal"
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers=headers,
        method="POST"
    )

    try:
        with urllib.request.urlopen(req) as response:
            if response.status in (200, 201, 204):
                return True
            print(f"⚠️ [REST ERROR] Table {table} returned status: {response.status}")
            return False
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8")
        print(f"❌ [REST HTTP ERROR] Table {table} ({e.code}): {error_body}")
        return False
    except Exception as e:
        print(f"❌ [REST ERROR] Table {table}: {e}")
        return False


def sync_portfolio_state():
    """Syncs current portfolio balances & high-water marks."""
    if not PORTFOLIO_FILE.exists():
        print(f"⚠️ Portfolio state file not found: {PORTFOLIO_FILE}")
        return

    with open(PORTFOLIO_FILE, "r") as f:
        state = json.load(f)

    payload = [{
        "id": 1,
        "initial_capital": float(state.get("initial_capital", 100000.0)),
        "cash": float(state.get("cash", 100000.0)),
        "portfolio_value": float(state.get("portfolio_value", 100000.0)),
        "high_water_mark": float(state.get("high_water_mark", 100000.0)),
        "max_drawdown_pct": float(state.get("max_drawdown_pct", 0.0)),
        "cumulative_net_pnl": float(state.get("cumulative_net_pnl", 0.0)),
        "cumulative_fees_paid": float(state.get("cumulative_fees_paid", 0.0)),
        "total_trades": int(state.get("total_trades", 0)),
        "winning_trades": int(state.get("winning_trades", 0)),
        "updated_at": _bkk_ts(state.get("updated_at"))
    }]

    success = post_to_supabase_rest("portfolio_state", payload, on_conflict="id")
    if success:
        print("✅ [SYNC SUCCESS] Portfolio state synchronized to Supabase.")


def sync_trading_ledger():
    """Syncs all rows in paper_trading_ledger.csv to trading_ledger table."""
    if not LEDGER_FILE.exists():
        print(f"⚠️ Ledger file not found: {LEDGER_FILE}")
        return

    df = pd.read_csv(LEDGER_FILE)
    if df.empty:
        print("ℹ️ Ledger file is empty, nothing to sync.")
        return

    df = _clean_df(df)

    records = []
    for _, row in df.iterrows():
        entry = {
            "timestamp": _bkk_ts(row.get("Timestamp")),
            "event": row.get("Event") or "HOLD",
            "ticker": row.get("Ticker"),
            "opened_date": row.get("Opened_Date") or None,
            "settled_date": row.get("Settled_Date") or None,
            "action": row.get("Action") or "HOLD",
            "entry_price": _num(row.get("Entry_Price")),
            "exit_price": _num(row.get("Exit_Price")),
            "predicted_return_pct": _num(row.get("Predicted_Return_%")),
            "actual_return_pct": _num(row.get("Actual_Return_%")),
            "units": _num(row.get("Units"), 0, int),
            "gross_pnl_thb": _num(row.get("Gross_PnL_THB"), 0.0),
            "friction_fees_thb": _num(row.get("Friction_Fees_THB"), 0.0),
            "net_pnl_thb": _num(row.get("Net_PnL_THB"), 0.0),
            "portfolio_value_thb": _num(row.get("Portfolio_Value_THB"), 100000.0),
            "max_drawdown_pct": _num(row.get("Max_Drawdown_%"), 0.0),
            "effective_hurdle_pct": _num(row.get("Effective_Hurdle_%"), 0.80),
            "decision_reason": row.get("Decision_Reason")
        }
        records.append(entry)

    if records:
        # Upsert (ทุกรอบส่งทั้งไฟล์ จึงต้อง merge ตาม key เพื่อไม่ให้แถวซ้ำ)
        success = post_to_supabase_rest("trading_ledger", records, on_conflict="timestamp,ticker,event")
        if success:
            print(f"✅ [SYNC SUCCESS] {len(records)} ledger rows synchronized to Supabase.")


def sync_predictions_log():
    """Syncs daily Same-Day + Next-Day predictions (Task 1-3) with their resolved actuals."""
    frames = []
    for path in PREDICTIONS_FILES:
        if path.exists():
            frames.append(pd.read_csv(path, dtype={"Feature_Date": str, "Target_Date": str}))
        else:
            print(f"⚠️ Predictions log not found: {path}")
    if not frames:
        return

    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        print("ℹ️ Predictions log is empty, nothing to sync.")
        return
    df = _clean_df(df)

    records = []
    for _, row in df.iterrows():
        correct = row.get("Correct")
        records.append({
            "timestamp": _bkk_ts(row.get("Timestamp")),
            "ticker": row.get("Ticker"),
            "horizon": row.get("Horizon"),
            "task": row.get("Task"),
            "model": row.get("Model"),
            "feature_date": row.get("Feature_Date"),
            "price_status": row.get("Price_Status"),
            "target_date": row.get("Target_Date") or None,
            "base_close": _num(row.get("Base_Close")),
            "predicted_close": _num(row.get("Predicted_Close")),
            "predicted_return_pct": _num(row.get("Predicted_Return_%")),
            "predicted_label": row.get("Predicted_Label"),
            "probability": _num(row.get("Probability")),
            "actual_close": _num(row.get("Actual_Close")),
            "actual_return_pct": _num(row.get("Actual_Return_%")),
            "actual_label": row.get("Actual_Label"),
            "is_correct": None if correct is None else str(correct) == "True",
            "abs_error_thb": _num(row.get("Abs_Error_THB")),
            "status": row.get("Status") or "PENDING",
        })

    success = post_to_supabase_rest("predictions_log", records, on_conflict="timestamp,ticker,task")
    if success:
        print(f"✅ [SYNC SUCCESS] {len(records)} prediction rows synchronized to Supabase.")


def main():
    print("================================================================================")
    print("🚀 [SUPABASE SYNC] STARTING SYNCHRONIZATION")
    print("================================================================================")
    if not SUPABASE_URL or not SUPABASE_KEY:
        print("💡 SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not detected in current shell.")
        print("   Run with: SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python3 paper_trading/sync_to_supabase.py")
        print("   This script will be executed automatically in GitHub Actions!")
        return
    if not SUPABASE_URL.startswith("https://"):
        print("❌ SUPABASE_URL must be only the project URL, e.g. https://abcd1234.supabase.co")
        print("   (check the GitHub secret: paste the value only, without 'SUPABASE_URL =' or quotes)")
        sys.exit(1)

    sync_portfolio_state()
    sync_trading_ledger()
    sync_predictions_log()
    print("================================================================================")
    if SYNC_FAILURES:
        print(f"❌ [SUPABASE SYNC] FAILED for: {', '.join(SYNC_FAILURES)}")
        print("================================================================================")
        sys.exit(1)
    print("🏁 [SUPABASE SYNC] COMPLETED")
    print("================================================================================")


if __name__ == "__main__":
    main()
