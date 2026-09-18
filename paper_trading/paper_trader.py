#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
========================================================================================
📊 ADVANCED QUANT PAPER TRADING HARNESS & REAL-TIME LEDGER (CN340 MACHINE LEARNING)
========================================================================================
Purpose:
  Simulate real-time daily trading for ADVANC & KBANK starting September 28.
  - Fetches latest daily market prices via yfinance ('ADVANC.BK', 'KBANK.BK') or local CSV fallback.
  - Generates ML signals across all 6 models (Price, Direction, Even/Odd).
  - Enforces strict institutional financial realities:
      * Broker Commission: 0.157% + VAT 7% = 0.168% per side (0.336% round-trip)
      * Bid-Ask Slippage: 1 Tick (0.50 THB for ADVANC, 1.00 THB / 0.50 THB for KBANK)
      * Selective Hurdle Filtering (Filters out noise & choppy sideways chop)
  - Tracks High-Water Mark, Running Equity, Cumulative Net PnL, and Max Drawdown (MDD %).
  - Persists all executions and decisions to 'paper_trading/logs/paper_trading_ledger.csv'.

Usage:
  python3 paper_trading/paper_trader.py --ticker ALL --mode simulate
  python3 paper_trading/paper_trader.py --ticker ADVANC --mode live
  python3 paper_trading/paper_trader.py --ticker KBANK --hurdle 0.5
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

# Import Feature Builders for each task
from task1_price.features import build_features as build_task1_features
from task2_direction.features import build_features as build_task2_features
from task1_next_day_price.features import build_next_day_features as build_task1_next_features
from task2_next_day_direction.features import build_next_day_features as build_task2_next_features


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


def fetch_stock_data(ticker: str, mode: str = "simulate", days_back: int = 60) -> pd.DataFrame:
    """Fetch recent market data via yfinance or load from historical project datasets."""
    yf_symbol = f"{ticker}.BK"
    
    if mode == "live":
        try:
            import yfinance as yf
            print(f" 🌐 Fetching live market data for {yf_symbol} from Yahoo Finance...")
            df_yf = yf.download(yf_symbol, period=f"{days_back}d", interval="1d", progress=False)
            if df_yf is not None and len(df_yf) >= 30:
                df_yf = df_yf.reset_index()
                if isinstance(df_yf.columns, pd.MultiIndex):
                    df_yf.columns = [col[0] for col in df_yf.columns]
                df_yf.rename(columns={
                    'Date': 'Date', 'Open': 'Open', 'High': 'High',
                    'Low': 'Low', 'Close': 'Close', 'Volume': 'Volume'
                }, inplace=True)
                df_yf['Date'] = pd.to_datetime(df_yf['Date']).dt.strftime('%Y-%m-%d')
                print(f" ✅ Successfully fetched {len(df_yf)} daily bars from Yahoo Finance ({df_yf['Date'].iloc[0]} to {df_yf['Date'].iloc[-1]}).")
                return df_yf
            else:
                print(f" ⚠️ Yahoo Finance returned insufficient data. Falling back to local historical CSV...")
        except Exception as e:
            print(f" ⚠️ Yahoo Finance fetch failed ({e}). Falling back to local historical CSV...")

    # Fallback to project CSV data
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


def load_pending_trades() -> dict:
    """Load open (unsettled) signals keyed by ticker. Each pending trade was opened using
    the price/data available on `opened_date` and must be settled against the FIRST actual
    close that arrives on a later trading date — never against the model's own prediction."""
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


def load_or_init_portfolio(initial_capital: float = 1_000_000.0) -> dict:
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


def run_paper_trading(ticker: str, mode: str = "simulate", hurdle: float = 0.5, capital: float = 1_000_000.0):
    """Execute trading decision engine for a specific stock."""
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
    # REAL market close that has now arrived. PnL must NEVER be computed from the model's own
    # prediction (that would make every trade a guaranteed "win" by construction); it can only
    # be computed once the actual future price is observed.
    pending = load_pending_trades()
    portfolio = load_or_init_portfolio(initial_capital=capital)
    settle_record = None
    if ticker in pending:
        p = pending[ticker]
        if trade_date > p["opened_date"]:
            actual_exit_price = curr_close
            direction = 1.0 if p["action"] == "BUY / LONG" else -1.0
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

    # 2. Build Features using dedicated task feature builders
    df_feats_t1 = build_task1_features(df_raw, tick_size=tick_size)
    df_feats_t2 = build_task2_features(df_raw, tick_size=tick_size)
    df_feats_t1_next = build_task1_next_features(df_raw, tick_size=tick_size)
    df_feats_t2_next = build_task2_next_features(df_raw, tick_size=tick_size)

    # 3. Load Model Artifacts
    m_task1 = load_model_artifact(ticker, "task1_price")
    m_task2 = load_model_artifact(ticker, "task2_direction")
    m_task1_next = load_model_artifact(ticker, "task1_next_day_price")
    m_task2_next = load_model_artifact(ticker, "task2_next_day_direction")

    # 4. Generate Predictions
    # Model 1: Task 1 Price
    pred_ret_t1 = 0.0
    if m_task1 is not None:
        X1 = df_feats_t1[m_task1['feature_columns']].iloc[[-1]]
        if m_task1.get('scaler') and m_task1.get('model_name') in ['ANN', 'SVM', 'Ridge']:
            X1_val = m_task1['scaler'].transform(X1.values)
        else:
            X1_val = X1.values
        pred_ret_t1 = float(m_task1['model'].predict(X1_val)[0])
    pred_price_t1 = prev_close * (1.0 + pred_ret_t1)

    # Model 2: Task 2 Direction
    prob_up_t2 = 0.5
    pred_dir_t2 = 1
    if m_task2 is not None:
        X2 = df_feats_t2[m_task2['feature_columns']].iloc[[-1]]
        if m_task2.get('scaler') and m_task2.get('model_name') in ['ANN', 'SVM', 'LogisticRegression']:
            X2_val = m_task2['scaler'].transform(X2.values)
        else:
            X2_val = X2.values
        if hasattr(m_task2['model'], 'predict_proba'):
            prob_up_t2 = float(m_task2['model'].predict_proba(X2_val)[0, 1])
        else:
            prob_up_t2 = float(m_task2['model'].predict(X2_val)[0])
        pred_dir_t2 = int(prob_up_t2 >= 0.5)

    # Model 3: Next Day Direction
    prob_up_next = 0.5
    pred_dir_next = 1
    if m_task2_next is not None:
        X_next = df_feats_t2_next[m_task2_next['feature_columns']].iloc[[-1]]
        if m_task2_next.get('scaler') and m_task2_next.get('winner_model_name') in ['ANN', 'SVM', 'LogisticRegression']:
            X_next_val = m_task2_next['scaler'].transform(X_next.values)
        else:
            X_next_val = X_next.values
        if hasattr(m_task2_next['model'], 'predict_proba'):
            prob_up_next = float(m_task2_next['model'].predict_proba(X_next_val)[0, 1])
        else:
            prob_up_next = float(m_task2_next['model'].predict(X_next_val)[0])
        pred_dir_next = int(prob_up_next >= 0.5)

    print(f"\n🤖 MODEL SIGNALS & CONSENSUS:")
    print(f"  • Task 1 Price Forecast       : {pred_price_t1:.2f} THB (Exp Return: {pred_ret_t1*100:+.2f}%)")
    print(f"  • Task 2 Direction Classifier : {'UP 📈' if pred_dir_t2==1 else 'DOWN 📉'} (P(Up) = {prob_up_t2*100:.1f}%)")
    print(f"  • Next-Day Direction Forecast : {'UP 📈' if pred_dir_next==1 else 'DOWN 📉'} (P(Up) = {prob_up_next*100:.1f}%)")

    # 5. Financial Friction Rules
    comm_pct_roundtrip = 0.157 * 1.07 * 2  # 0.336%
    slippage_pct = (tick_size / curr_close) * 100.0
    total_friction_pct = comm_pct_roundtrip + slippage_pct

    # 6. Quantitative Hurdle Decision Gate
    exp_abs_ret = abs(pred_ret_t1 * 100.0)
    decision = "HOLD (NOISE FILTERED)"
    action = "HOLD"
    trade_units = 0
    trade_executed = False

    if exp_abs_ret >= hurdle and (prob_up_t2 >= 0.55 or prob_up_t2 <= 0.45):
        if pred_ret_t1 > 0 and prob_up_t2 >= 0.50:
            action = "BUY / LONG"
            decision = f"✅ CRUSHES HURDLE ({exp_abs_ret:.2f}% >= {hurdle:.2f}% & P(Up)={prob_up_t2*100:.1f}%)"
            trade_executed = True
        elif pred_ret_t1 < 0 and prob_up_t2 <= 0.50:
            action = "SELL / SHORT"
            decision = f"✅ CRUSHES HURDLE ({exp_abs_ret:.2f}% >= {hurdle:.2f}% & P(Down)={(1-prob_up_t2)*100:.1f}%)"
            trade_executed = True
    else:
        decision = f"⏸️ SKIPPED CHOPPY DAY (Expected Move {exp_abs_ret:.2f}% < Hurdle {hurdle:.2f}%)"

    print(f"\n⚖️ DECISION GATE:")
    print(f"  • Hurdle Threshold : |ΔP%| >= {hurdle:.2f}%")
    print(f"  • Friction Cost    : Round-Trip Fees = {comm_pct_roundtrip:.3f}% | Slippage = {slippage_pct:.3f}% | Total = {total_friction_pct:.3f}%")
    print(f"  • Decision Status  : {decision}")
    print(f"  • Action Assigned  : {action}")

    # 7. Open New Pending Signal (NOT settled yet — PnL is unknown until a future close arrives)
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
            "predicted_return_pct": round(pred_ret_t1 * 100, 3),
            "position_size": position_size,
            "friction_cost": friction_cost,
            "units": trade_units
        }
        save_pending_trades(pending)
        print(f"\n📝 OPENED PENDING {action}: Entry @ {curr_close:.2f} THB on {trade_date} "
              f"(Predicted Return: {pred_ret_t1*100:+.2f}%) — will settle against the actual close on the NEXT trading day.")

    # 8. Append to Audit Ledger CSV (this run's decision — PnL, if any, is logged separately by the
    # SETTLEMENT phase above once the real outcome is known)
    record = {
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Event": "OPEN" if trade_executed else "HOLD",
        "Ticker": ticker,
        "Opened_Date": trade_date,
        "Settled_Date": "",
        "Action": action,
        "Entry_Price": curr_close if trade_executed else "",
        "Exit_Price": "",
        "Predicted_Return_%": round(pred_ret_t1 * 100, 3),
        "Actual_Return_%": "",
        "Units": trade_units,
        "Gross_PnL_THB": "",
        "Friction_Fees_THB": round(friction_cost, 2) if trade_executed else "",
        "Net_PnL_THB": "",
        "Portfolio_Value_THB": round(portfolio["portfolio_value"], 2),
        "Max_Drawdown_%": round(portfolio["max_drawdown_pct"], 2),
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
    parser.add_argument("--hurdle", type=float, default=0.5, help="Minimum Expected Return Hurdle %% to execute (default: 0.5%%)")
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="Initial Portfolio Capital in THB (default: 1,000,000)")
    args = parser.parse_args()

    tickers = ["ADVANC", "KBANK"] if args.ticker == "ALL" else [args.ticker]
    for t in tickers:
        run_paper_trading(ticker=t, mode=args.mode, hurdle=args.hurdle, capital=args.capital)


if __name__ == "__main__":
    main()
