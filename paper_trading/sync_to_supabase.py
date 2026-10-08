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
- Dashboard tables read by web/ (full refresh or upsert each run): predictions, task4_decisions,
  prices_daily, model_runs, job_runs  (needs supabase/migrations/0002_dashboard_horizon.sql)

Environment Variables:
  SUPABASE_URL              : e.g. 'https://xyzcompany.supabase.co'
  SUPABASE_SERVICE_ROLE_KEY : Supabase service_role secret key (allows write/upsert)
========================================================================================
"""

import os
import sys
import json
import hashlib
import urllib.request
import urllib.error
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PORTFOLIO_FILE = BASE_DIR / "paper_trading" / "logs" / "portfolio_state.json"
LEDGER_FILE = BASE_DIR / "paper_trading" / "logs" / "paper_trading_ledger.csv"
TASK4_FILE = BASE_DIR / "paper_trading" / "logs" / "task4_decisions.csv"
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


def delete_from_supabase(table: str, filter_qs: str) -> bool:
    """DELETE rows matching a PostgREST filter (e.g. 'ticker=not.is.null'); used for full refreshes."""
    req = urllib.request.Request(
        f"{SUPABASE_URL}/rest/v1/{table}?{filter_qs}",
        headers={"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}", "Prefer": "return=minimal"},
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(req) as response:
            return response.status in (200, 204)
    except urllib.error.HTTPError as e:
        print(f"❌ [REST HTTP ERROR] DELETE {table} ({e.code}): {e.read().decode('utf-8')}")
    except Exception as e:
        print(f"❌ [REST ERROR] DELETE {table}: {e}")
    SYNC_FAILURES.append(table)
    return False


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
            "predicted_close_tick": _num(row.get("Predicted_Close_Tick")),
            "predicted_return_pct": _num(row.get("Predicted_Return_%")),
            "predicted_label": row.get("Predicted_Label"),
            "probability": _num(row.get("Probability")),
            "actual_close": _num(row.get("Actual_Close")),
            "actual_return_pct": _num(row.get("Actual_Return_%")),
            "actual_label": row.get("Actual_Label"),
            "is_correct": None if correct is None else str(correct) == "True",
            "abs_error_thb": _num(row.get("Abs_Error_THB")),
            "tick_error_thb": _num(row.get("Tick_Error_THB")),
            "status": row.get("Status") or "PENDING",
        })

    success = post_to_supabase_rest("predictions_log", records, on_conflict="timestamp,ticker,task")
    if success:
        print(f"✅ [SYNC SUCCESS] {len(records)} prediction rows synchronized to Supabase.")


# ======================================================================================
# Dashboard tables (web/ reads these; schema: supabase/migrations/0001 + 0002)
# ======================================================================================
TICKERS = ["ADVANC", "KBANK"]
MODELS_DIR = BASE_DIR / "models"
DASH_TASK = {"task1": "t1_price", "task2": "t2_direction", "task3": "t3_parity"}
DASH_HORIZON = {"Next-Day": "next_day", "Same-Day": "same_day"}
MODEL_ARTIFACT_TASKS = [
    "task1_next_day_price", "task2_next_day_direction", "task3_next_day_evenodd",
    "task1_price", "task2_direction", "task3_evenodd",
]


def _next_weekday(date_str: str) -> str:
    d = pd.Timestamp(date_str) + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _updown_bit(label):
    return None if not label else (1.0 if label == "UP" else 0.0)


def _even_bit(label):
    return None if not label else (1.0 if label == "EVEN" else 0.0)


def build_dashboard_predictions(df: pd.DataFrame) -> list:
    """
    predictions_*.csv -> 'predictions' rows: one row per ticker/target_date/task/horizon.
    If a day was predicted more than once, keep the CLOSE run over INTRADAY, then the latest run.
    Pending Next-Day rows have no Target_Date yet -> use the next weekday after Feature_Date.
    """
    df = df.copy()
    df["horizon"] = df["Horizon"].map(DASH_HORIZON)
    df["task"] = df["Task"].str[:5].map(DASH_TASK)
    df["target_date"] = [
        t if t else (f if h == "same_day" else _next_weekday(f))
        for t, f, h in zip(df["Target_Date"].fillna(""), df["Feature_Date"].astype(str), df["horizon"])
    ]
    df["_close"] = (df["Price_Status"] == "CLOSE").astype(int)
    df = (df.sort_values(["_close", "Timestamp"])
            .drop_duplicates(["Ticker", "target_date", "task", "horizon"], keep="last")
            .sort_values(["target_date", "Ticker", "horizon", "task"]))
    df = _clean_df(df)

    rows = []
    for _, r in df.iterrows():
        task, pl, al = r["task"], r["Predicted_Label"], r["Actual_Label"]
        if task == "t1_price":
            # show the tick-rounded price (a price that can actually trade); fall back to the raw value
            pred_value = _num(r.get("Predicted_Close_Tick")) or _num(r["Predicted_Close"])
            actual_value = _num(r["Actual_Close"])
        elif task == "t2_direction":
            pred_value, actual_value = _num(r["Probability"]), _updown_bit(al)
        else:
            pred_value, actual_value = _num(r["Probability"]), _even_bit(al)
        correct = r["Correct"]
        rows.append({
            "ticker": r["Ticker"],
            "target_date": r["target_date"],
            "task": task,
            "horizon": r["horizon"],
            "predicted_value": pred_value,
            "predicted_label": pl.lower() if pl else None,
            "threshold": 0.5 if task == "t2_direction" else None,
            "model_version": r["Model"],
            "is_backfill": False,
            "created_at": _bkk_ts(r["Timestamp"]),
            "actual_value": actual_value,
            "actual_label": al.lower() if al else None,
            "is_correct": None if correct is None else str(correct) == "True",
            "abs_error": (_num(r.get("Tick_Error_THB")) if _num(r.get("Tick_Error_THB")) is not None
                          else _num(r["Abs_Error_THB"])) if task == "t1_price" else None,
        })
    return rows


def build_dashboard_decisions(ledger: pd.DataFrame) -> list:
    """Ledger OPEN -> 'buy' filled at the entry close; SETTLE -> 'sell' filled at the exit close.
    HOLD rows are skipped (the dashboard hides 'hold' anyway)."""
    rows = []
    for _, r in _clean_df(ledger).iterrows():
        if r["Event"] == "OPEN":
            date, price, action, pos, sec = r["Opened_Date"], _num(r["Entry_Price"]), "buy", 1, "01"
        elif r["Event"] == "SETTLE":
            date, price, action, pos, sec = r["Settled_Date"], _num(r["Exit_Price"]), "sell", 0, "00"
        else:
            continue
        if "SHORT" in str(r["Action"]):
            action, pos = ("short", -1) if r["Event"] == "OPEN" else ("cover", 0)
        # settle-then-open on the same close must not collide on unique (ticker, bar_ts)
        bar_ts = f"{date}T16:30:{sec}+07:00"
        rows.append({
            "ticker": r["Ticker"], "decided_at": _bkk_ts(r["Timestamp"]), "bar_ts": bar_ts,
            "price_seen": price, "prev_position": 1 - pos if action in ("buy", "sell") else None,
            "target_position": pos, "action": action, "reason": r["Decision_Reason"],
            "status": "filled", "fill_price": price, "fill_time": bar_ts,
            "fee_est": _num(r["Friction_Fees_THB"]),
            "rule_name": f"hurdle_{r['Effective_Hurdle_%'] or 0.8}pct_long_only", "is_backfill": False,
        })
    return rows


def sync_dashboard_predictions():
    frames = [pd.read_csv(p, dtype={"Feature_Date": str, "Target_Date": str}) for p in PREDICTIONS_FILES if p.exists()]
    if not frames:
        return
    rows = build_dashboard_predictions(pd.concat(frames, ignore_index=True))
    # full refresh: pending rows get their real target_date once resolved, so stale keys must go
    if delete_from_supabase("predictions", "ticker=not.is.null") and post_to_supabase_rest("predictions", rows):
        print(f"✅ [SYNC SUCCESS] {len(rows)} dashboard prediction rows -> predictions")


def build_dashboard_task4(decisions: pd.DataFrame) -> list:
    """ploy-v2 live Task 4 (paper_trading/logs/task4_decisions.csv) -> 'task4_decisions' rows.
    One row per ticker per close; the position change is filled at that close."""
    rows = []
    for _, r in _clean_df(decisions).iterrows():
        bar_ts = f"{r['Bar_Date']}T16:30:00+07:00"
        close = _num(r["Close"])
        rows.append({
            "ticker": r["Ticker"], "decided_at": _bkk_ts(r["Timestamp"]), "bar_ts": bar_ts,
            "price_seen": close,
            "t1_pred_close": round(close * (1 + _num(r["Pred_Return_%"]) / 100), 4) if close else None,
            "t2_proba_up": _num(r["Proba_Up"]), "t2_threshold": 0.5,
            "prev_position": _num(r["Prev_Position"]), "target_position": _num(r["Target_Position"]),
            "action": r["Action"],
            "reason": f"{r['Strategy']} · T1 {r['T1_Model']} {_num(r['Pred_Return_%']):+.3f}% · "
                      f"T2 {r['T2_Model']} P(up) {_num(r['Proba_Up']):.2f}",
            "status": "filled" if r["Action"] != "hold" else "skipped",
            "fill_price": close if r["Action"] != "hold" else None,
            "fill_time": bar_ts if r["Action"] != "hold" else None,
            "fee_est": _num(r["Cost_%"]),
            "rule_name": f"ploy_v2 {r['Strategy']}", "is_backfill": False,
        })
    return rows


def sync_dashboard_decisions():
    """Web Task 4 tab = ploy-v2 live Task 4 (see TASK4_PLAN.md). The paper_trader hurdle ledger
    stays in trading_ledger / portfolio_state."""
    if not TASK4_FILE.exists():
        print(f"ℹ️ {TASK4_FILE.name} not found yet, skipping task4_decisions")
        return
    rows = build_dashboard_task4(pd.read_csv(TASK4_FILE, dtype={"Bar_Date": str}))
    if delete_from_supabase("task4_decisions", "ticker=not.is.null") and (not rows or post_to_supabase_rest("task4_decisions", rows)):
        print(f"✅ [SYNC SUCCESS] {len(rows)} Task 4 decisions -> task4_decisions")


def sync_dashboard_prices(days: int = 120):
    """Daily bars from Yahoo Finance -> prices_daily (yfinance Close is already dividend-adjusted)."""
    try:
        import yfinance as yf
    except ImportError:
        print("⚠️ yfinance not installed, skipping prices_daily")
        return
    rows = []
    for t in TICKERS:
        try:
            from paper_trading.paper_trader import fetch_history_bars, fetch_backup_quote
            df = fetch_history_bars(t, days=days)
        except Exception:
            df = yf.download(f"{t}.BK", period=f"{days}d", interval="1d", progress=False, auto_adjust=False)
        if df is None or df.empty:
            print(f"⚠️ No market data for {t}")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        if len(df) > 0 and pd.isna(df["Close"].iloc[-1]):
            try:
                quote = fetch_backup_quote(t)
                if quote:
                    last_idx = df.index[-1]
                    for col in ["Open", "High", "Low", "Close", "Volume"]:
                        df.loc[last_idx, col] = quote[col]
            except Exception:
                pass
        for date, b in df.dropna(subset=["Close"]).iterrows():
            rows.append({
                "ticker": t, "date": date.strftime("%Y-%m-%d"),
                "open": float(b["Open"]), "high": float(b["High"]), "low": float(b["Low"]),
                "close": float(b.get("Adj Close", b["Close"])), "adj_close": float(b.get("Adj Close", b["Close"])),
                "close_raw": float(b["Close"]), "source": "yfinance",
                "volume": int(b["Volume"]) if pd.notna(b["Volume"]) else None,
            })
    if rows and post_to_supabase_rest("prices_daily", rows, on_conflict="ticker,date"):
        print(f"✅ [SYNC SUCCESS] {len(rows)} daily bars -> prices_daily")


def sync_dashboard_models():
    """models/*.pkl -> model_runs (winner + selected features per ticker/task)."""
    try:
        import joblib
    except ImportError:
        return
    rows = []
    for t in TICKERS:
        for task in MODEL_ARTIFACT_TASKS:
            path = MODELS_DIR / f"{t}_{task}_model.pkl"
            if not path.exists():
                continue
            try:
                art = joblib.load(path)
            except Exception as e:
                print(f"⚠️ Could not load {path.name}: {e}")
                continue
            winner = art.get("winner_model_name") or art.get("model_name") or type(art["model"]).__name__
            rows.append({
                "ticker": t, "task": task,
                # content hash: stable across CI checkouts (mtime is not), changes only when retrained
                "model_version": "pkl-" + hashlib.md5(path.read_bytes()).hexdigest()[:8],
                "winner": winner, "params": art.get("hyperparameters"),
                "selected_features": list(art.get("feature_columns") or []),
                "storage_path": f"models/{path.name}",
            })
    if rows and post_to_supabase_rest("model_runs", json.loads(json.dumps(rows, default=str)),
                                      on_conflict="ticker,task,model_version"):
        print(f"✅ [SYNC SUCCESS] {len(rows)} models -> model_runs")


def sync_dashboard_job(started_at: str):
    status = "failed" if SYNC_FAILURES else "ok"
    message = "sync failed: " + ", ".join(SYNC_FAILURES) if SYNC_FAILURES else "daily predictions + ledger synced"
    post_to_supabase_rest("job_runs", [{
        "job": os.environ.get("JOB_NAME", "daily"), "started_at": started_at,
        "finished_at": pd.Timestamp.now(tz="Asia/Bangkok").isoformat(),
        "status": status, "data_source": "yfinance", "message": message,
    }])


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

    started_at = pd.Timestamp.now(tz="Asia/Bangkok").isoformat()
    sync_portfolio_state()
    sync_trading_ledger()
    sync_predictions_log()
    # tables the web dashboard reads
    sync_dashboard_predictions()
    sync_dashboard_decisions()
    sync_dashboard_prices()
    sync_dashboard_models()
    sync_dashboard_job(started_at)
    print("================================================================================")
    if SYNC_FAILURES:
        print(f"❌ [SUPABASE SYNC] FAILED for: {', '.join(SYNC_FAILURES)}")
        print("================================================================================")
        sys.exit(1)
    print("🏁 [SUPABASE SYNC] COMPLETED")
    print("================================================================================")


if __name__ == "__main__":
    main()
