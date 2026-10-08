#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
========================================================================================
📊 ADVANCED QUANT PAPER TRADING HARNESS & REAL-TIME LEDGER (CN340 MACHINE LEARNING)
========================================================================================
Purpose:
  Simulate real-time daily trading for ADVANC & KBANK starting September 28.
  - Fetches latest daily market prices via yfinance ('ADVANC.BK', 'KBANK.BK') or local CSV fallback.
  - Generates ML signals across all Next-Day models (Task 1 Ahead Price, Task 2 Ahead Direction, Task 3 Ahead Even/Odd)
    and reports Same-Day models for diagnostic comparison.
  - Synchronizes Signal Horizon with Settlement Horizon:
      * Signal: Predicted Return from Close(t) to Close(t+1)
      * Order Entry: Close(t)
      * Settle: Close(t+1)
  - Uses inference-specific feature engineering that preserves the latest day t without dropping it.
  - Enforces strict institutional financial realities:
      * Broker Commission: 0.157% + VAT 7% = 0.168% per side (0.336% round-trip)
      * Bid-Ask Slippage: 1 Tick (0.50 THB for ADVANC, 1.00 THB / 0.50 THB for KBANK)
      * Dynamic Hurdle Gate: Enforces Hurdle >= Round-trip Friction Cost (0.62% - 0.74%) + Buffer
      * Long-Only Execution: Respects Thai SET retail cash account reality (no naked shorting).
        Shorting is disabled by default (or requires --allow-short with explicit SBL borrow assumption).
  - Checks live market hours to warn when prices are intraday vs official ATC close.
  - Tracks High-Water Mark, Running Equity, Cumulative Net PnL, and Max Drawdown (MDD %).
  - Persists all executions and decisions to 'paper_trading/logs/paper_trading_ledger.csv'.

Usage:
  python3 paper_trading/paper_trader.py --ticker ALL --mode simulate
  python3 paper_trading/paper_trader.py --ticker ADVANC --mode live
  python3 paper_trading/paper_trader.py --ticker KBANK --hurdle 0.80
  python3 paper_trading/paper_trader.py --reset
========================================================================================
"""

import os
import sys
import argparse
import datetime
import numpy as np
import pandas as pd
import joblib

# Setup Directories
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

LOGS_DIR = os.path.join(CURRENT_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)
LEDGER_CSV = os.path.join(LOGS_DIR, "paper_trading_ledger.csv")
PORTFOLIO_STATE_FILE = os.path.join(LOGS_DIR, "portfolio_state.json")
PENDING_TRADES_FILE = os.path.join(LOGS_DIR, "pending_trades.json")
# แยกไฟล์ตามชุดโมเดล: Next-Day เป็นชุดหลัก, Same-Day เป็นชุดรอง
PREDICTION_LOG_FILES = {
    "Next-Day": os.path.join(LOGS_DIR, "predictions_next_day.csv"),
    "Same-Day": os.path.join(LOGS_DIR, "predictions_same_day.csv"),
}

PREDICTION_LOG_COLUMNS = [
    "Timestamp", "Ticker", "Horizon", "Task", "Model", "Feature_Date", "Price_Status", "Target_Date",
    "Base_Close", "Predicted_Close", "Predicted_Close_Tick", "Predicted_Return_%", "Predicted_Label", "Probability",
    "Actual_Close", "Actual_Return_%", "Actual_Label", "Correct", "Abs_Error_THB", "Tick_Error_THB", "Status"
]

# Import Feature Builders for each task
from task1_price.features import build_features as build_task1_features
from task2_direction.features import build_features as build_task2_features
from task3_evenodd.features import build_features as build_task3_features
from task1_next_day_price.features import build_next_day_inference_features as build_task1_next_features
from task2_next_day_direction.features import build_next_day_inference_features as build_task2_next_features
from task3_next_day_evenodd.features import build_next_day_inference_features as build_task3_next_features


def get_tick_size(ticker: str, price: float = None) -> float:
    """Thai SET Tick Size table rules"""
    if price is not None:
        if price < 2.0:
            return 0.01
        elif price < 5.0:
            return 0.02
        elif price < 10.0:
            return 0.05
        elif price < 25.0:
            return 0.10
        elif price < 100.0:
            return 0.25
        elif price < 200.0:
            return 0.50
        elif price < 400.0:
            return 1.00
        else:
            return 2.00
    return 0.50 if "ADVANC" in ticker else 1.00


def check_thai_market_status():
    """
    Check if current time is within Thai SET trading hours (UTC+7: 10:00-16:40 Mon-Fri).
    Returns (is_market_open: bool, warning_message: str)
    """
    utc_now = datetime.datetime.now(datetime.timezone.utc)
    bkk_now = utc_now + datetime.timedelta(hours=7)

    is_weekday = bkk_now.weekday() < 5
    market_start_m = 10 * 60
    market_end_m = 16 * 60 + 40
    curr_m = bkk_now.hour * 60 + bkk_now.minute

    is_open = is_weekday and (market_start_m <= curr_m <= market_end_m)
    if is_open:
        msg = (
            f"⚠️ INTRADAY WARNING ({bkk_now.strftime('%H:%M:%S')} ICT): Thai SET market is currently ACTIVE.\n"
            f"   Yahoo Finance latest candle is an INTRADAY bar, not the finalized official closing price (ATC).\n"
            f"   For official daily paper trading execution, run this script after 16:45 ICT."
        )
        return True, msg
    return False, ""


def fetch_backup_quote(ticker: str) -> dict:
    """Fetch latest market quote via multiple fallback APIs when yf.download() returns NaN."""
    yf_symbol = f"{ticker}.BK"

    # Fallback 1: Direct Yahoo Chart REST API (query1/query2)
    for host in ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]:
        try:
            import requests
            url = f"https://{host}/v8/finance/chart/{yf_symbol}?range=1d&interval=1d"
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200:
                data = r.json()
                res = data.get("chart", {}).get("result", [])
                if res:
                    meta = res[0].get("meta", {})
                    close_p = meta.get("regularMarketPrice")
                    high_p = meta.get("regularMarketDayHigh")
                    low_p = meta.get("regularMarketDayLow")
                    open_p = meta.get("regularMarketOpen")
                    vol = meta.get("regularMarketVolume", 0)

                    if open_p is None:
                        try:
                            quotes = res[0].get("indicators", {}).get("quote", [{}])[0]
                            opens = [x for x in quotes.get("open", []) if x is not None]
                            if opens:
                                open_p = opens[0]
                        except Exception:
                            pass
                    if open_p is None and close_p is not None:
                        open_p = close_p

                    if close_p is not None and not np.isnan(close_p):
                        print(f" 🔄 [Fallback API] Retrieved live quote for {yf_symbol} from Yahoo Chart REST API ({host}): Close={close_p}")
                        return {
                            "Open": float(open_p if open_p is not None else close_p),
                            "High": float(high_p if high_p is not None else close_p),
                            "Low": float(low_p if low_p is not None else close_p),
                            "Close": float(close_p),
                            "Volume": int(vol if vol is not None else 0),
                        }
        except Exception:
            pass

    # Fallback 2: yfinance fast_info
    try:
        import yfinance as yf
        t = yf.Ticker(yf_symbol)
        fi = t.fast_info
        last_p = getattr(fi, "last_price", None)
        if last_p is not None and not np.isnan(last_p):
            print(f" 🔄 [Fallback API] Retrieved live quote for {yf_symbol} from yfinance fast_info: Close={last_p}")
            open_v = getattr(fi, "open", None)
            high_v = getattr(fi, "day_high", None)
            low_v = getattr(fi, "day_low", None)
            vol_v = getattr(fi, "last_volume", 0)
            return {
                "Open": float(open_v if open_v is not None and not np.isnan(open_v) else last_p),
                "High": float(high_v if high_v is not None and not np.isnan(high_v) else last_p),
                "Low": float(low_v if low_v is not None and not np.isnan(low_v) else last_p),
                "Close": float(last_p),
                "Volume": int(vol_v if vol_v is not None and not np.isnan(vol_v) else 0),
            }
    except Exception:
        pass

    return None


def fetch_history_bars(ticker: str, days: int = 60) -> pd.DataFrame:
    """Fetch recent market bars via multiple APIs (yf.download -> Ticker.history -> direct Chart REST API)."""
    yf_symbol = f"{ticker}.BK"
    df_yf = None

    try:
        import yfinance as yf
        df_yf = yf.download(yf_symbol, period=f"{days}d", interval="1d", progress=False)
        if df_yf is not None and len(df_yf) >= 30:
            df_yf = df_yf.reset_index()
            if isinstance(df_yf.columns, pd.MultiIndex):
                df_yf.columns = [col[0] for col in df_yf.columns]
            df_yf.rename(columns={
                'Date': 'Date', 'Open': 'Open', 'High': 'High',
                'Low': 'Low', 'Close': 'Close', 'Volume': 'Volume'
            }, inplace=True)
        else:
            df_yf = None
    except Exception:
        df_yf = None

    # Fallback API 1: Ticker.history if yf.download returned < 30 bars
    if df_yf is None or len(df_yf) < 30:
        try:
            import yfinance as yf
            t_obj = yf.Ticker(yf_symbol)
            hist = t_obj.history(period=f"{days}d", interval="1d")
            if hist is not None and len(hist) >= 30:
                df_yf = hist.reset_index()
                if 'Date' in df_yf.columns:
                    df_yf = df_yf[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
        except Exception:
            pass

    # Fallback API 2: Direct Yahoo Chart REST API if still < 30 bars
    if df_yf is None or len(df_yf) < 30:
        for host in ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]:
            try:
                import requests
                url = f"https://{host}/v8/finance/chart/{yf_symbol}?range={days}d&interval=1d"
                headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
                r = requests.get(url, headers=headers, timeout=8)
                if r.status_code == 200:
                    data = r.json()
                    res = data.get("chart", {}).get("result", [])
                    if res:
                        ts = res[0].get("timestamp", [])
                        q = res[0].get("indicators", {}).get("quote", [{}])[0]
                        df_cand = pd.DataFrame({
                            "Date": pd.to_datetime(ts, unit="s"),
                            "Open": q.get("open", []),
                            "High": q.get("high", []),
                            "Low": q.get("low", []),
                            "Close": q.get("close", []),
                            "Volume": q.get("volume", [])
                        })
                        if len(df_cand) >= 30:
                            df_yf = df_cand
                            break
            except Exception:
                pass

    return df_yf


def fetch_stock_data(ticker: str, mode: str = "simulate", days_back: int = 60) -> pd.DataFrame:
    """Fetch recent market data via yfinance or load from historical project datasets."""
    yf_symbol = f"{ticker}.BK"

    if mode == "live":
        is_open, warning_msg = check_thai_market_status()
        if is_open:
            print(f"\n{warning_msg}\n")

        try:
            print(f" 🌐 Fetching live market data for {yf_symbol} from Yahoo Finance...")
            df_yf = fetch_history_bars(ticker, days=days_back)
            if df_yf is not None and len(df_yf) >= 30:
                # Manual bars (paper_trading/manual_bars.csv) override Yahoo bars that came back as NaN placeholders
                manual_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manual_bars.csv")
                if os.path.exists(manual_csv):
                    df_man = pd.read_csv(manual_csv)
                    df_man = df_man[df_man['Ticker'] == ticker]
                    for _, mrow in df_man.iterrows():
                        mdate = pd.to_datetime(mrow['Date'])
                        hit = pd.to_datetime(df_yf['Date']) == mdate
                        if hit.any() and df_yf.loc[hit, 'Close'].isna().all():
                            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                                df_yf.loc[hit, col] = mrow[col]
                            print(f" 🛠️ Applied manual bar for {ticker} {mrow['Date']} (Close {mrow['Close']}) over NaN Yahoo bar.")
                # Fallback API: auto-patch latest bar if OHLC are NaN
                bad = df_yf[df_yf[['Open', 'High', 'Low', 'Close']].isna().any(axis=1)]
                if len(bad) > 0:
                    last_idx = df_yf.index[-1]
                    if last_idx in bad.index:
                        backup = fetch_backup_quote(ticker)
                        if backup:
                            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                                df_yf.loc[last_idx, col] = backup[col]
                            bar_date_str = pd.to_datetime(df_yf.loc[last_idx, 'Date']).strftime('%Y-%m-%d')
                            print(f" 🛠️ Auto-patched latest NaN bar for {ticker} on {bar_date_str} via fallback API (Close: {backup['Close']}).")
                # Never predict from stale data: a NaN price bar means Yahoo has no valid data for that day yet
                bad = df_yf[df_yf[['Open', 'High', 'Low', 'Close']].isna().any(axis=1)]
                if len(bad) > 0:
                    bad_dates = ", ".join(pd.to_datetime(bad['Date']).dt.strftime('%Y-%m-%d'))
                    raise RuntimeError(
                        f"Yahoo Finance returned NaN prices for {yf_symbol} on {bad_dates}. "
                        f"Refusing to fall back to an older bar. Wait for Yahoo to fix it, "
                        f"or add the bar to paper_trading/manual_bars.csv."
                    )
                df_yf['Date'] = pd.to_datetime(df_yf['Date']).dt.strftime('%Y-%m-%d')
                print(f" ✅ Successfully fetched {len(df_yf)} daily bars from Yahoo Finance ({df_yf['Date'].iloc[0]} to {df_yf['Date'].iloc[-1]}).")
                return df_yf
            else:
                raise RuntimeError(
                    f"Yahoo Finance returned insufficient data for {yf_symbol} "
                    f"(expected >= 30 bars, got {len(df_yf) if df_yf is not None else 0}). "
                    f"Live mode strictly forbids falling back to outdated local CSV."
                )
        except Exception as e:
            raise RuntimeError(
                f"Failed to fetch live market data for {yf_symbol} from Yahoo Finance: {e}. "
                f"Live mode strictly forbids falling back to outdated local CSV to prevent corrupted ledger records."
            )

    # Simulate mode: load project CSV data
    data_dir = os.path.join(PROJECT_ROOT, "data")
    csv_file = os.path.join(data_dir, f"{ticker}_full_2021_2026.csv")
    if os.path.exists(csv_file):
        df_csv = pd.read_csv(csv_file)
        df_csv['Date'] = pd.to_datetime(df_csv['Date']).dt.strftime('%Y-%m-%d')
        print(f" 📂 Loaded {len(df_csv)} rows from local historical file: {csv_file}")
        return df_csv
    else:
        raise FileNotFoundError(f"Could not find historical dataset for {ticker} at {csv_file}")


def load_model_artifact(ticker: str, task_name: str):
    """Load model artifact dictionary containing model, scaler, and feature_columns."""
    models_dir = os.path.join(PROJECT_ROOT, "models")
    filename = f"{ticker}_{task_name}_model.pkl"
    filepath = os.path.join(models_dir, filename)

    if not os.path.exists(filepath):
        print(f" ❌ Model artifact not found at {filepath}. Please check training runs.")
        return None

    return joblib.load(filepath)


def predict_with_artifact(artifact: dict, df_feats: pd.DataFrame, scaled_models: list):
    """
    Predict on the latest feature row, applying the scaler only for models trained on scaled
    inputs (must mirror the scaled-model list in the task's run.py).
    Returns (prediction, probability_of_class_1 or None, model_name).
    """
    model_name = artifact.get('winner_model_name') or artifact.get('model_name') or type(artifact['model']).__name__
    X = df_feats[artifact['feature_columns']].iloc[[-1]]
    if artifact.get('scaler') and model_name in scaled_models:
        X_val = artifact['scaler'].transform(X.values)
    else:
        X_val = X.values
    model = artifact['model']
    pred = float(model.predict(X_val)[0])
    prob = float(model.predict_proba(X_val)[0, 1]) if hasattr(model, 'predict_proba') else None
    return pred, prob, model_name


def round_to_tick(ticker: str, price: float, base_close: float = None) -> float:
    """
    ปัดราคาทายให้ลงช่องราคาจริงของ SET (ราคาปิดจริงอยู่บนช่องราคาเสมอ เช่น 200-400 บาท ขยับทีละ 1.00)
    ปัดไปช่องที่ใกล้ที่สุด ถ้าตกกึ่งกลางพอดี (เช่น 345.50) ปัดตามทิศที่โมเดลทายเทียบกับ base_close
    (ไม่ใช้ round() ของ Python เพราะปัดครึ่งไปหาเลขคู่ ทำให้ราคาเอียงไปทางคู่)
    """
    tick = get_tick_size(ticker, price)
    steps = price / tick
    lower = np.floor(steps)
    frac = steps - lower
    if abs(frac - 0.5) < 1e-9:
        n = lower + 1 if (base_close is None or price >= base_close) else lower
    else:
        n = lower + 1 if frac > 0.5 else lower
    return round(float(n * tick), 2)


def price_parity(price: float) -> str:
    """
    นิยาม Even/Odd ตรงกับ Label ที่ใช้ Train ทั้งสอง Task: round(Close) คู่ = EVEN
    (task3_evenodd ใช้คอลัมน์ Target_Even_Odd ใน CSV ซึ่งเป็นราคาเต็มบาท, task3_next_day_evenodd ใช้ round(Close))
    """
    return "EVEN" if int(np.round(price)) % 2 == 0 else "ODD"


def load_predictions_log(log_path: str) -> pd.DataFrame:
    if os.path.exists(log_path):
        try:
            df = pd.read_csv(log_path, dtype={"Feature_Date": str, "Target_Date": str})
            return df.reindex(columns=PREDICTION_LOG_COLUMNS).astype(object)
        except Exception:
            pass
    return pd.DataFrame(columns=PREDICTION_LOG_COLUMNS, dtype=object)


def resolve_prediction_row(row: pd.Series, df_raw: pd.DataFrame, final_date: str):
    """
    Fill Actual_* columns once the real close for the prediction's target day exists.
    Same-Day targets Close(Feature_Date); Next-Day targets the first trading day after Feature_Date.
    Bars dated after final_date (e.g. an intraday candle while the market is open) are not used.
    """
    feature_date = str(row["Feature_Date"])
    if row["Horizon"] == "Same-Day":
        target_bars = df_raw[df_raw['Date'] == feature_date]
    else:
        target_bars = df_raw[df_raw['Date'] > feature_date]
    target_bars = target_bars[target_bars['Date'] <= final_date]
    if target_bars.empty:
        return row

    target = target_bars.iloc[0]
    actual_close = float(target['Close'])
    base_close = float(row["Base_Close"])
    row["Target_Date"] = target['Date']
    row["Actual_Close"] = round(actual_close, 4)
    row["Actual_Return_%"] = round((actual_close - base_close) / base_close * 100.0, 3)

    task = row["Task"]
    if task.startswith("task1"):
        row["Actual_Label"] = "UP" if actual_close > base_close else "DOWN"
        # Abs_Error_THB = ค่าดิบของโมเดล (ใช้คิด MAE/RMSE ให้ตรงกับตอนเทรน)
        # Correct / Tick_Error_THB = ราคาที่ปัดลงช่องราคาแล้วต้องตรงกับราคาปิดจริงเป๊ะ ไม่งั้นนับว่าผิด
        row["Abs_Error_THB"] = round(abs(actual_close - float(row["Predicted_Close"])), 4)
        tick_pred = row["Predicted_Close_Tick"]
        if tick_pred in (None, "") or pd.isna(tick_pred):
            tick_pred = round_to_tick(row["Ticker"], float(row["Predicted_Close"]), base_close)
            row["Predicted_Close_Tick"] = tick_pred
        row["Tick_Error_THB"] = round(abs(actual_close - float(tick_pred)), 2)
        row["Correct"] = row["Tick_Error_THB"] == 0
    elif task.startswith("task2"):
        row["Actual_Label"] = "UP" if actual_close > base_close else "DOWN"
        row["Correct"] = row["Predicted_Label"] == row["Actual_Label"]
    else:
        row["Actual_Label"] = price_parity(actual_close)
        row["Correct"] = row["Predicted_Label"] == row["Actual_Label"]
    row["Status"] = "RESOLVED"
    return row


def log_predictions(ticker: str, new_rows: list, df_raw: pd.DataFrame, final_date: str) -> None:
    """
    Append this run's predictions to the log file of their horizon (every run is kept, never
    overwritten — key: Timestamp + Ticker + Task) and resolve every PENDING prediction of this
    ticker whose actual close is now available.
    """
    for horizon, log_path in PREDICTION_LOG_FILES.items():
        rows = [r for r in new_rows if r["Horizon"] == horizon]
        df_log = load_predictions_log(log_path)
        # รันซ้ำ (เช่นกด Run workflow) ต้องไม่บันทึกคำทำนายที่ให้ผลเหมือนเดิมซ้ำ:
        # - Next-Day จากราคาปิดจริง (CLOSE) ของวันเดียวกันให้ผลเดิมทุกครั้ง
        # - Same-Day ใช้แค่ราคาเปิด จึงให้ผลเดิมทั้งวันไม่ว่ารันตอนไหน
        if not df_log.empty:
            dup_src = df_log if horizon == "Same-Day" else df_log[df_log["Price_Status"] == "CLOSE"]
            logged = set(zip(dup_src["Ticker"], dup_src["Task"], dup_src["Feature_Date"].astype(str)))
            rows = [r for r in rows
                    if not ((horizon == "Same-Day" or r["Price_Status"] == "CLOSE")
                            and (r["Ticker"], r["Task"], str(r["Feature_Date"])) in logged)]
        if rows:
            df_new = pd.DataFrame(rows, columns=PREDICTION_LOG_COLUMNS, dtype=object)
            df_log = df_new if df_log.empty else pd.concat([df_log, df_new], ignore_index=True)
        if df_log.empty:
            continue

        mask = (df_log["Ticker"] == ticker) & (df_log["Status"] == "PENDING")
        resolved_count = 0
        for idx in df_log.index[mask]:
            df_log.loc[idx] = resolve_prediction_row(df_log.loc[idx].copy(), df_raw, final_date)
            resolved_count += int(df_log.at[idx, "Status"] == "RESOLVED")

        df_log = df_log.sort_values(["Feature_Date", "Timestamp", "Ticker", "Task"], kind="stable")
        df_log.to_csv(log_path, index=False)
        print(f" 🗂️ Logged {len(rows)} {horizon} predictions for {ticker} ({resolved_count} pending resolved with actual closes) -> {log_path}")


def load_pending_trades() -> dict:
    """Load open (unsettled) signals keyed by ticker."""
    import json
    if os.path.exists(PENDING_TRADES_FILE):
        try:
            with open(PENDING_TRADES_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_pending_trades(pending: dict) -> None:
    import json
    with open(PENDING_TRADES_FILE, "w") as f:
        json.dump(pending, f, indent=2)


def reset_paper_trading_ledger(initial_capital: float = 100_000.0):
    """Clean all paper trading logs, pending trades, and portfolio state for a fresh start."""
    import json
    if os.path.exists(LEDGER_CSV):
        os.remove(LEDGER_CSV)
    if os.path.exists(PENDING_TRADES_FILE):
        os.remove(PENDING_TRADES_FILE)
    for log_path in PREDICTION_LOG_FILES.values():
        if os.path.exists(log_path):
            os.remove(log_path)

    state = {
        "initial_capital": initial_capital,
        "cash": initial_capital,
        "portfolio_value": initial_capital,
        "high_water_mark": initial_capital,
        "max_drawdown_pct": 0.0,
        "cumulative_net_pnl": 0.0,
        "cumulative_fees_paid": 0.0,
        "total_trades": 0,
        "winning_trades": 0,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(PORTFOLIO_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

    # Initialize empty ledger CSV
    cols = [
        "Timestamp", "Event", "Ticker", "Opened_Date", "Settled_Date",
        "Action", "Entry_Price", "Exit_Price", "Predicted_Return_%",
        "Actual_Return_%", "Units", "Gross_PnL_THB", "Friction_Fees_THB",
        "Net_PnL_THB", "Portfolio_Value_THB", "Max_Drawdown_%",
        "Effective_Hurdle_%", "Decision_Reason"
    ]
    pd.DataFrame(columns=cols).to_csv(LEDGER_CSV, index=False)
    print(f" 🧹 Successfully wiped and reset paper trading logs at {LOGS_DIR} (Capital: {initial_capital:,.2f} THB).")


def load_or_init_portfolio(initial_capital: float = 100_000.0) -> dict:
    """Load persistent portfolio ledger state (Equity, Cash, High-Water Mark, MDD)."""
    import json
    if os.path.exists(PORTFOLIO_STATE_FILE):
        try:
            with open(PORTFOLIO_STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass

    state = {
        "initial_capital": initial_capital,
        "cash": initial_capital,
        "portfolio_value": initial_capital,
        "high_water_mark": initial_capital,
        "max_drawdown_pct": 0.0,
        "cumulative_net_pnl": 0.0,
        "cumulative_fees_paid": 0.0,
        "total_trades": 0,
        "winning_trades": 0,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(PORTFOLIO_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)
    return state


def update_portfolio_state(state: dict, trade_pnl: float, friction_fees: float, is_win: bool):
    """Update running portfolio equity and max drawdown."""
    import json
    state["portfolio_value"] += trade_pnl
    state["cash"] += trade_pnl
    state["cumulative_net_pnl"] += trade_pnl
    state["cumulative_fees_paid"] += friction_fees
    state["total_trades"] += 1
    if is_win:
        state["winning_trades"] += 1

    # High Water Mark & MDD
    if state["portfolio_value"] > state["high_water_mark"]:
        state["high_water_mark"] = state["portfolio_value"]

    current_dd = (state["portfolio_value"] - state["high_water_mark"]) / state["high_water_mark"] * 100.0
    if current_dd < state["max_drawdown_pct"]:
        state["max_drawdown_pct"] = current_dd

    state["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(PORTFOLIO_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def is_already_recorded_in_ledger(ticker: str, trade_date: str) -> bool:
    """Check if an OPEN or HOLD record for this ticker and market bar date already exists in the ledger."""
    if not os.path.exists(LEDGER_CSV):
        return False
    try:
        df_led = pd.read_csv(LEDGER_CSV)
        if df_led.empty or 'Ticker' not in df_led.columns or 'Opened_Date' not in df_led.columns:
            return False
        matched = df_led[
            (df_led['Ticker'] == ticker) &
            (df_led['Opened_Date'].astype(str) == str(trade_date)) &
            (df_led['Event'].isin(['OPEN', 'HOLD']))
        ]
        return len(matched) > 0
    except Exception:
        return False


def run_paper_trading(ticker: str, mode: str = "simulate", hurdle: float = 0.80, capital: float = 100_000.0, allow_short: bool = False, force: bool = False, predictions_only: bool = False, horizon: str = "all"):
    """Execute trading decision engine for a specific stock.
    predictions_only: log model predictions only — no settlement, no ledger row, no new pending trade."""
    print(f"\n{'='*80}")
    print(f"🚀 [PAPER TRADING ENGINE] PROCESSING TICKER: {ticker} (Mode: {mode.upper()})")
    print(f"{'='*80}")

    # 1. Fetch Data
    df_raw = fetch_stock_data(ticker, mode=mode)
    current_bar = df_raw.iloc[-1]
    prev_bar = df_raw.iloc[-2] if len(df_raw) > 1 else current_bar
    trade_date = current_bar['Date']
    curr_close = float(current_bar['Close'])
    prev_close = float(prev_bar['Close'])
    tick_size = get_tick_size(ticker, curr_close)

    print(f" 📅 Market Bar Date : {trade_date}")
    print(f" 💵 Current Close    : {curr_close:.2f} THB (Prev Close: {prev_close:.2f} THB | Tick: {tick_size:.2f} THB)")

    # 1b. 🔔 SETTLEMENT PHASE — Settle any pending signal opened on an earlier run against the
    # REAL market close that has now arrived.
    pending = load_pending_trades()
    portfolio = load_or_init_portfolio(initial_capital=capital)
    settle_record = None
    if predictions_only:
        print(f"\n📋 PREDICTIONS-ONLY RUN: skipping settlement, ledger and order phases.")
    elif ticker in pending:
        p = pending[ticker]
        if trade_date > p["opened_date"]:
            actual_exit_price = curr_close
            is_long = "BUY" in p["action"]
            direction = 1.0 if is_long else -1.0
            actual_return_pct = (actual_exit_price - p["entry_price"]) / p["entry_price"] * 100.0
            gross_pnl = p["position_size"] * (actual_return_pct / 100.0) * direction
            net_pnl = gross_pnl - p["friction_cost"]
            is_win = net_pnl > 0
            update_portfolio_state(portfolio, net_pnl, p["friction_cost"], is_win)
            settle_record = {
                "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Event": "SETTLE",
                "Ticker": ticker,
                "Opened_Date": p["opened_date"],
                "Settled_Date": trade_date,
                "Action": p["action"],
                "Entry_Price": p["entry_price"],
                "Exit_Price": actual_exit_price,
                "Predicted_Return_%": p["predicted_return_pct"],
                "Actual_Return_%": round(actual_return_pct, 3),
                "Units": p["units"],
                "Gross_PnL_THB": round(gross_pnl, 2),
                "Friction_Fees_THB": round(p["friction_cost"], 2),
                "Net_PnL_THB": round(net_pnl, 2),
                "Portfolio_Value_THB": round(portfolio["portfolio_value"], 2),
                "Max_Drawdown_%": round(portfolio["max_drawdown_pct"], 2),
                "Effective_Hurdle_%": p.get("effective_hurdle_pct", ""),
                "Decision_Reason": "Settled against actual market close"
            }
            print(f"\n💵 SETTLEMENT: Pending {p['action']} opened {p['opened_date']} @ {p['entry_price']:.2f} -> Settled {trade_date} @ {actual_exit_price:.2f}")
            print(f"   Actual Return = {actual_return_pct:+.3f}% (Model had predicted {p['predicted_return_pct']:+.3f}%) | Net PnL = {net_pnl:+,.2f} THB")
            del pending[ticker]
            save_pending_trades(pending)
        else:
            print(f"\n⏳ Pending {p['action']} opened {p['opened_date']} @ {p['entry_price']:.2f} still awaiting next trading day's close to settle (no new bar yet).")
    else:
        print(f"\n⏳ No open pending trade for {ticker}.")

    if settle_record is not None:
        df_settle = pd.DataFrame([settle_record])
        if not os.path.exists(LEDGER_CSV):
            df_settle.to_csv(LEDGER_CSV, index=False)
        else:
            df_settle.to_csv(LEDGER_CSV, mode='a', header=False, index=False)

    # 2. Build Features using dedicated inference builders (PRESERVES LAST ROW!)
    # ฟีเจอร์ต้องใช้ Tick คงที่ชุดเดียวกับตอน Train (task*/run.py) ส่วน tick_size ตามราคาใช้คิด Slippage เท่านั้น
    feature_tick_size = get_tick_size(ticker)
    df_feats_t1_next = build_task1_next_features(df_raw, tick_size=feature_tick_size)
    df_feats_t2_next = build_task2_next_features(df_raw, tick_size=feature_tick_size)
    df_feats_t3_next = build_task3_next_features(df_raw, tick_size=feature_tick_size)

    # Same-day features (diagnostic display + prediction log only, never for trade decisions)
    df_feats_t1_sameday = build_task1_features(df_raw, tick_size=feature_tick_size)
    df_feats_t2_sameday = build_task2_features(df_raw, tick_size=feature_tick_size)
    df_feats_t3_sameday = build_task3_features(df_raw, tick_size=feature_tick_size)

    # Verify that the last row of inference features matches trade_date
    feat_date_t1 = df_feats_t1_next['Date'].iloc[-1]
    if hasattr(feat_date_t1, 'strftime'):
        feat_date_t1 = feat_date_t1.strftime('%Y-%m-%d')
    print(f" 🔍 Inference Feature Date: {feat_date_t1} (Synchronized with Market Date: {trade_date})")

    # 3. Load Model Artifacts
    m_task1_next = load_model_artifact(ticker, "task1_next_day_price")
    m_task2_next = load_model_artifact(ticker, "task2_next_day_direction")
    m_task3_next = load_model_artifact(ticker, "task3_next_day_evenodd")
    m_task1_sameday = load_model_artifact(ticker, "task1_price")
    m_task2_sameday = load_model_artifact(ticker, "task2_direction")
    m_task3_sameday = load_model_artifact(ticker, "task3_evenodd")

    # 4. Generate Predictions (scaled-model lists mirror each task's run.py)
    REGRESSION_SCALED = ['ANN', 'SVM', 'Ridge']
    CLASSIFIER_SCALED = ['ANN', 'SVM', 'LogisticRegression']

    # Model A: Task 1 NEXT-DAY Price & Return (PRIMARY TRADING ENGINE SIGNAL)
    pred_ret_next = 0.0
    model_name_t1_next = "N/A"
    if m_task1_next is not None:
        pred_ret_next, _, model_name_t1_next = predict_with_artifact(m_task1_next, df_feats_t1_next, REGRESSION_SCALED)
    pred_price_next = curr_close * (1.0 + pred_ret_next)

    # Model B: Task 2 NEXT-DAY Direction (PRIMARY CONSENSUS FILTER)
    prob_up_next = 0.5
    pred_dir_next = 1
    model_name_t2_next = "N/A"
    if m_task2_next is not None:
        pred, prob, model_name_t2_next = predict_with_artifact(m_task2_next, df_feats_t2_next, CLASSIFIER_SCALED)
        prob_up_next = prob if prob is not None else pred
        pred_dir_next = int(prob_up_next >= 0.5)

    # Model C: Task 3 NEXT-DAY Even/Odd Parity
    prob_even_next = 0.5
    pred_eo_next = 1
    model_name_t3_next = "N/A"
    if m_task3_next is not None:
        pred, prob, model_name_t3_next = predict_with_artifact(m_task3_next, df_feats_t3_next, CLASSIFIER_SCALED)
        prob_even_next = prob if prob is not None else pred
        pred_eo_next = int(prob_even_next >= 0.5)

    # Diagnostics: Same-Day Models (for retrospective audit only, NOT for trade decisions!)
    # Same-Day predicts Close(t) relative to Close(t-1) using day t's Open
    sameday_base_close = float(df_feats_t1_sameday['Close_prev'].iloc[-1])
    pred_ret_sameday = 0.0
    model_name_t1_sameday = "N/A"
    if m_task1_sameday is not None:
        pred_ret_sameday, _, model_name_t1_sameday = predict_with_artifact(m_task1_sameday, df_feats_t1_sameday, REGRESSION_SCALED)

    prob_up_sameday = 0.5
    pred_dir_sameday = 1
    model_name_t2_sameday = "N/A"
    if m_task2_sameday is not None:
        pred, prob, model_name_t2_sameday = predict_with_artifact(m_task2_sameday, df_feats_t2_sameday, CLASSIFIER_SCALED)
        prob_up_sameday = prob if prob is not None else pred
        pred_dir_sameday = int(prob_up_sameday >= 0.5)

    # SVC ของ Task 3 Same-Day ไม่มี predict_proba -> ใช้ Class ที่ทายตรงๆ และไม่บันทึกความน่าจะเป็น
    prob_even_sameday = None
    pred_eo_sameday = 1
    model_name_t3_sameday = "N/A"
    if m_task3_sameday is not None:
        pred, prob_even_sameday, model_name_t3_sameday = predict_with_artifact(m_task3_sameday, df_feats_t3_sameday, CLASSIFIER_SCALED)
        pred_eo_sameday = int(prob_even_sameday >= 0.5) if prob_even_sameday is not None else int(pred)

    print(f"\n🤖 EXECUTABLE NEXT-DAY (T+1) PREDICTIONS:")
    print(f"  • Task 1 Ahead Price Forecast : {pred_price_next:.2f} THB (Exp Return: {pred_ret_next*100:+.2f}% | Model: {model_name_t1_next})")
    print(f"  • Task 2 Ahead Direction      : {'UP 📈' if pred_dir_next==1 else 'DOWN 📉'} (P(Up) = {prob_up_next*100:.1f}% | Model: {model_name_t2_next})")
    print(f"  • Task 3 Ahead Parity         : {'EVEN' if pred_eo_next==1 else 'ODD'} (P(Even) = {prob_even_next*100:.1f}% | Model: {model_name_t3_next})")
    print(f"  [Diagnostic Same-Day Signals : T1 ExpRet={pred_ret_sameday*100:+.2f}%, T2 P(Up)={prob_up_sameday*100:.1f}%, "
          f"T3 {'EVEN' if pred_eo_sameday==1 else 'ODD'} (Informational Only)]")

    # 4b. Prediction Log — บันทึกคำทำนายทั้ง 6 โมเดล (Same-Day + Next-Day) ทุกวัน และเติมผลจริงเมื่อมีราคาปิด
    # ระหว่างตลาดเปิด แท่งล่าสุดยังเป็นราคา Intraday จึงไม่ใช้ Resolve คำทำนาย
    market_open = mode == "live" and check_thai_market_status()[0]
    final_date = df_raw['Date'].iloc[-2] if market_open and len(df_raw) > 1 else trade_date
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def pred_row(horizon, task, model_name, base_close, pred_close=None, pred_ret=None, label=None, prob=None):
        return {
            "Timestamp": now_str, "Ticker": ticker, "Horizon": horizon, "Task": task, "Model": model_name,
            "Feature_Date": trade_date, "Price_Status": "INTRADAY" if market_open else "CLOSE", "Target_Date": "", "Base_Close": round(base_close, 4),
            "Predicted_Close": round(pred_close, 4) if pred_close is not None else "",
            "Predicted_Close_Tick": round_to_tick(ticker, pred_close, base_close) if pred_close is not None else "",
            "Predicted_Return_%": round(pred_ret * 100, 3) if pred_ret is not None else "",
            "Predicted_Label": label or "",
            "Probability": round(prob, 4) if prob is not None else "",
            "Actual_Close": "", "Actual_Return_%": "", "Actual_Label": "", "Correct": "", "Abs_Error_THB": "", "Tick_Error_THB": "",
            "Status": "PENDING",
        }

    prediction_rows = []
    if m_task1_sameday is not None:
        prediction_rows.append(pred_row("Same-Day", "task1_price", model_name_t1_sameday, sameday_base_close,
                                        pred_close=sameday_base_close * (1.0 + pred_ret_sameday), pred_ret=pred_ret_sameday,
                                        label="UP" if pred_ret_sameday > 0 else "DOWN"))
    if m_task2_sameday is not None:
        prediction_rows.append(pred_row("Same-Day", "task2_direction", model_name_t2_sameday, sameday_base_close,
                                        label="UP" if pred_dir_sameday == 1 else "DOWN", prob=prob_up_sameday))
    if m_task3_sameday is not None:
        prediction_rows.append(pred_row("Same-Day", "task3_evenodd", model_name_t3_sameday, sameday_base_close,
                                        label="EVEN" if pred_eo_sameday == 1 else "ODD", prob=prob_even_sameday))
    if m_task1_next is not None:
        prediction_rows.append(pred_row("Next-Day", "task1_next_day_price", model_name_t1_next, curr_close,
                                        pred_close=pred_price_next, pred_ret=pred_ret_next,
                                        label="UP" if pred_ret_next > 0 else "DOWN"))
    if m_task2_next is not None:
        prediction_rows.append(pred_row("Next-Day", "task2_next_day_direction", model_name_t2_next, curr_close,
                                        label="UP" if pred_dir_next == 1 else "DOWN", prob=prob_up_next))
    if m_task3_next is not None:
        prediction_rows.append(pred_row("Next-Day", "task3_next_day_evenodd", model_name_t3_next, curr_close,
                                        label="EVEN" if pred_eo_next == 1 else "ODD", prob=prob_even_next))
    if horizon != "all":
        wanted = "Same-Day" if horizon == "same-day" else "Next-Day"
        prediction_rows = [r for r in prediction_rows if r["Horizon"] == wanted]
    today_bkk = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=7)).strftime("%Y-%m-%d")
    if horizon == "same-day" and mode == "live" and trade_date != today_bkk:
        # รอบเช้า: ยังไม่มีแท่งราคาของวันนี้ (Yahoo ดีเลย์ หรือวันหยุดตลาด) -> ไม่บันทึกคำทำนายของวันเก่า
        print(f" ⏭️ No {today_bkk} bar yet for {ticker} (latest {trade_date}); skipping Same-Day logging.")
        prediction_rows = []
    elif horizon == "same-day" and mode == "live" and not market_open:
        # GitHub Actions cron มักดีเลย์หลายชั่วโมง -> ถ้ารอบเช้าไปรันหลังตลาดปิด ราคาปิดรู้แล้ว ไม่ใช่การทำนายจริง จึงไม่บันทึก
        print(f" ⏭️ Market closed at run time; skipping Same-Day logging for {ticker} (not a genuine pre-close prediction).")
        prediction_rows = []
    log_predictions(ticker, prediction_rows, df_raw, final_date)
    if predictions_only:
        return

    # 5. Financial Friction Rules & Hurdle Enforcement
    comm_pct_roundtrip = 0.157 * 1.07 * 2  # 0.33598%
    slippage_pct = (tick_size / curr_close) * 100.0  # 1 tick slippage
    total_friction_pct = comm_pct_roundtrip + slippage_pct

    # Ensure hurdle is economically viable (strictly exceeds round-trip friction!)
    min_viable_hurdle = total_friction_pct + 0.10
    effective_hurdle = hurdle
    if hurdle < total_friction_pct:
        print(f"\n  ⚠️ WARNING: Requested hurdle ({hurdle:.2f}%) is BELOW round-trip friction ({total_friction_pct:.2f}%).")
        print(f"     Raising effective hurdle to {min_viable_hurdle:.2f}% to avoid guaranteed negative expectancy.")
        effective_hurdle = min_viable_hurdle

    # 6. Quantitative Hurdle Decision Gate
    exp_abs_ret = abs(pred_ret_next * 100.0)
    decision = "HOLD (NOISE FILTERED)"
    action = "HOLD"
    trade_units = 0
    trade_executed = False

    is_bullish_consensus = (pred_ret_next * 100 >= effective_hurdle) and (prob_up_next >= 0.55)
    is_bearish_consensus = (pred_ret_next * 100 <= -effective_hurdle) and (prob_up_next <= 0.45)

    if is_bullish_consensus:
        action = "BUY / LONG"
        decision = f"✅ BULLISH CONSENSUS (+{pred_ret_next*100:.2f}% >= {effective_hurdle:.2f}% & P(Up)={prob_up_next*100:.1f}%)"
        trade_executed = True
    elif is_bearish_consensus:
        if allow_short:
            action = "SELL / SHORT"
            decision = f"✅ BEARISH CONSENSUS ({pred_ret_next*100:.2f}% <= -{effective_hurdle:.2f}% & P(Down)={(1-prob_up_next)*100:.1f}% | SBL Borrowing Mode)"
            trade_executed = True
        else:
            action = "HOLD"
            decision = f"⏸️ BEARISH SIGNAL FILTERED (SET Retail Cash Account cannot naked short. Preserving 100% Cash.)"
            trade_executed = False
    else:
        decision = f"⏸️ SKIPPED CHOPPY DAY (Expected Move {exp_abs_ret:.2f}% < Hurdle {effective_hurdle:.2f}% or Direction Neutral P(Up)={prob_up_next*100:.1f}%)"

    print(f"\n⚖️ DECISION GATE (T+1 FORECAST -> T+1 SETTLEMENT):")
    print(f"  • Effective Hurdle : |ΔP%| >= {effective_hurdle:.2f}% (User Hurdle: {hurdle:.2f}%)")
    print(f"  • Friction Cost    : Round-Trip Fees = {comm_pct_roundtrip:.3f}% | Slippage = {slippage_pct:.3f}% | Total = {total_friction_pct:.3f}%")
    print(f"  • Trading Mode     : {'ALLOW SHORT (SBL Assumption)' if allow_short else 'LONG-ONLY (SET Cash Account Reality)'}")
    print(f"  • Decision Status  : {decision}")
    print(f"  • Action Assigned  : {action}")

    # 7. Check Idempotency Guard (Prevent Duplicate HOLD/OPEN for Same Market Bar)
    already_logged = is_already_recorded_in_ledger(ticker, trade_date)
    if already_logged and not force:
        print(f"\nℹ️ IDEMPOTENCY GUARD: Market bar {trade_date} for {ticker} is ALREADY recorded in the ledger.")
        print(f"   Skipping duplicate ledger entry and pending order creation (use --force to override).")
        print(f"\n💼 PORTFOLIO STATUS AUDIT:")
        print(f"  • Portfolio Value    : {portfolio['portfolio_value']:,.2f} THB")
        print(f"  • Cumulative Net PnL : {portfolio['cumulative_net_pnl']:+,.2f} THB")
        print(f"  • Max Drawdown (MDD) : {portfolio['max_drawdown_pct']:.2f}%")
        print(f"  • Total Fees Paid    : {portfolio['cumulative_fees_paid']:,.2f} THB")
        print(f"  • Win Rate (Trades)  : {portfolio['winning_trades']}/{portfolio['total_trades']} ({portfolio['winning_trades']/max(portfolio['total_trades'], 1)*100:.1f}%)\n")
        return

    # 8. Open New Pending Signal (NOT settled yet — PnL is unknown until tomorrow's close arrives)
    already_pending = ticker in pending
    position_size = 0.0
    friction_cost = 0.0

    if trade_executed and already_pending:
        print(f"\n⚠️ SKIPPED OPENING NEW SIGNAL: a pending {pending[ticker]['action']} trade for {ticker} opened on "
              f"{pending[ticker]['opened_date']} is still unsettled. Only one open position per ticker is tracked.")
        trade_executed = False
        action = "HOLD (PENDING TRADE STILL OPEN)"
    elif trade_executed:
        position_size = portfolio["portfolio_value"] * 0.50  # Allocate 50% capital per stock
        trade_units = int(position_size / curr_close)
        friction_cost = position_size * (total_friction_pct / 100.0)
        pending[ticker] = {
            "opened_date": trade_date,
            "entry_price": curr_close,
            "action": action,
            "predicted_return_pct": round(pred_ret_next * 100, 3),
            "position_size": position_size,
            "friction_cost": friction_cost,
            "units": trade_units,
            "effective_hurdle_pct": round(effective_hurdle, 3)
        }
        save_pending_trades(pending)
        print(f"\n📝 OPENED PENDING {action}: Entry @ {curr_close:.2f} THB on {trade_date} "
              f"(Predicted Next-Day Return: {pred_ret_next*100:+.2f}%) — will settle against the actual close on the NEXT trading day.")

    # 8. Append to Audit Ledger CSV
    record = {
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Event": "OPEN" if trade_executed else "HOLD",
        "Ticker": ticker,
        "Opened_Date": trade_date,
        "Settled_Date": "",
        "Action": action,
        "Entry_Price": curr_close if trade_executed else "",
        "Exit_Price": "",
        "Predicted_Return_%": round(pred_ret_next * 100, 3),
        "Actual_Return_%": "",
        "Units": trade_units,
        "Gross_PnL_THB": "",
        "Friction_Fees_THB": round(friction_cost, 2) if trade_executed else "",
        "Net_PnL_THB": "",
        "Portfolio_Value_THB": round(portfolio["portfolio_value"], 2),
        "Max_Drawdown_%": round(portfolio["max_drawdown_pct"], 2),
        "Effective_Hurdle_%": round(effective_hurdle, 3),   # บันทึก Hurdle ที่ใช้จริง (ไม่ใช่ Input ดิบ)
        "Decision_Reason": decision
    }

    df_record = pd.DataFrame([record])
    if not os.path.exists(LEDGER_CSV):
        df_record.to_csv(LEDGER_CSV, index=False)
    else:
        df_record.to_csv(LEDGER_CSV, mode='a', header=False, index=False)

    print(f"\n💼 PORTFOLIO STATUS AUDIT:")
    print(f"  • Portfolio Value    : {portfolio['portfolio_value']:,.2f} THB")
    print(f"  • Cumulative Net PnL : {portfolio['cumulative_net_pnl']:+,.2f} THB")
    print(f"  • Max Drawdown (MDD) : {portfolio['max_drawdown_pct']:.2f}%")
    print(f"  • Total Fees Paid    : {portfolio['cumulative_fees_paid']:,.2f} THB")
    print(f"  • Win Rate (Trades)  : {portfolio['winning_trades']}/{portfolio['total_trades']} ({portfolio['winning_trades']/max(portfolio['total_trades'], 1)*100:.1f}%)")
    print(f" 💾 Appended trade log entry to: {LEDGER_CSV}\n")


def main():
    parser = argparse.ArgumentParser(description="CN340 Advanced Quant Paper Trading Harness")
    parser.add_argument("--ticker", type=str, default="ALL", choices=["ADVANC", "KBANK", "ALL"], help="Stock symbol to trade")
    parser.add_argument("--mode", type=str, default="simulate", choices=["simulate", "live"], help="Execution mode ('simulate' with CSV fallback or 'live' with yfinance)")
    parser.add_argument("--hurdle", type=float, default=0.80, help="Minimum Expected Return Hurdle %% to execute (default: 0.80%%)")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial Portfolio Capital in THB (default: 100,000)")
    parser.add_argument("--allow-short", action="store_true", help="Enable short selling (assumes institutional SBL / TFEX Single Stock Futures; default is Long-Only)")
    parser.add_argument("--force", action="store_true", help="Force appending ledger entry even if this market bar date is already recorded")
    parser.add_argument("--reset", action="store_true", help="Reset all trade logs, pending orders, and portfolio state to initial capital")
    parser.add_argument("--predictions-only", action="store_true", help="Only log model predictions (no settlement, ledger row or pending order) — safe to run intraday")
    parser.add_argument("--horizon", default="all", choices=["all", "next-day", "same-day"],
                        help="Which predictions to log (morning run: --predictions-only --horizon same-day)")
    args = parser.parse_args()

    if args.reset:
        reset_paper_trading_ledger(initial_capital=args.capital)
        return

    tickers = ["ADVANC", "KBANK"] if args.ticker == "ALL" else [args.ticker]
    for t in tickers:
        run_paper_trading(ticker=t, mode=args.mode, hurdle=args.hurdle, capital=args.capital, allow_short=args.allow_short, force=args.force, predictions_only=args.predictions_only, horizon=args.horizon)


if __name__ == "__main__":
    main()
