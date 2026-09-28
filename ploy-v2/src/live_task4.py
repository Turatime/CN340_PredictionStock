"""
Task 4 LIVE: run ploy-v2's trading-signal layer every trading day (paper trading).

Two modes:

  python src/live_task4.py --train
      Fits the Task 1 / Task 2 winners exactly like train_task4_trading.py (train split,
      model + hurdle chosen on val), picks the strategy with the best val Sharpe per ticker,
      and freezes everything into models/task4_live.pkl. Run once (or when retraining) so the
      daily decisions don't drift between runs (MLP sweeps are not bit-for-bit reproducible).

  python src/live_task4.py            (daily, after the SET close)
      Loads the frozen artifact, rebuilds the same indicators on the full price history
      (shared CSV + newer Yahoo Finance bars), predicts from the latest close and logs the
      target position for the next day to paper_trading/logs/task4_decisions.csv, together
      with the realized return of yesterday's position (idealized and after costs).

Positions follow ploy-v2 as-is: in [-1, +1] (short allowed). See TASK4_PLAN.md for the
known limitations and the plan to move this onto the production models with costs.
"""

import argparse
import datetime
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from backtest import compute_pnl_metrics
from features import build_features
from train_task1_price import train_and_evaluate as run_task1
from train_task2_direction import train_and_evaluate as run_task2
from train_task4_trading import best_hurdle_strategy

ARTIFACT = config.PROJECT_ROOT / "models" / "task4_live.pkl"
REPO_ROOT = config.PROJECT_ROOT.parent
DECISIONS_CSV = REPO_ROOT / "paper_trading" / "logs" / "task4_decisions.csv"
# one-way cost per unit of position change: commission 0.157% + VAT 7%, plus half a 1-tick spread
COMMISSION_PCT = 0.157 * 1.07
TICK = 1.00  # both tickers trade in the 200-400 THB band (SET tick 1.00)

DECISION_COLUMNS = [
    "Timestamp", "Ticker", "Bar_Date", "Close", "Strategy", "T1_Model", "T2_Model",
    "Pred_Return_%", "Proba_Up", "Signal", "Prev_Position", "Target_Position", "Action",
    "Prev_Bar_Date", "Day_Return_%", "Gross_PnL_%", "Cost_%", "Net_PnL_%",
    "Equity_Gross", "Equity_Net",
    # long-only version of the same signal (short -> flat), for SET cash accounts
    "LO_Prev_Position", "LO_Target_Position", "LO_Action",
    "LO_Gross_PnL_%", "LO_Cost_%", "LO_Net_PnL_%", "LO_Equity_Gross", "LO_Equity_Net",
]


def position_for(strategy: dict, pred_return: float, proba_up: float) -> tuple[float, float]:
    """Returns (signal, target position) for the chosen strategy."""
    kind = strategy["kind"]
    if kind.startswith("t1"):
        signal = pred_return
        if kind == "t1_continuous":
            return signal, float(np.clip(signal / strategy["cap"], -1, 1))
    else:
        signal = (proba_up - 0.5) * 2
        if kind == "t2_continuous":
            return signal, float(signal)
    return signal, float(np.sign(signal)) if abs(signal) >= strategy["hurdle"] else 0.0


# --------------------------------------------------------------------------------------
# --train
# --------------------------------------------------------------------------------------
def train():
    artifact = {"trained_at": datetime.datetime.now().isoformat(timespec="seconds"), "tickers": {}}
    for ticker in config.TICKERS:
        t1, t2 = run_task1(ticker), run_task2(ticker)
        m1, m2 = t1["models"][t1["best_model_name"]], t2["models"][t2["best_model_name"]]
        actual_return = (t1["actual_price"] - t1["close_val"]) / t1["close_val"]

        pred_return, proba_up = m1["pred_return"], m2["proba_up"]
        cap1 = float(np.percentile(np.abs(pred_return), 90))
        signal2 = (proba_up - 0.5) * 2
        h1 = best_hurdle_strategy(pred_return, actual_return, cap1)
        h2 = best_hurdle_strategy(signal2, actual_return, cap=1.0)
        candidates = {
            "Task1 return-sized (continuous)": ({"kind": "t1_continuous", "cap": cap1},
                                                compute_pnl_metrics(np.clip(pred_return / cap1, -1, 1), actual_return)),
            f"Task1 hurdle ({h1['hurdle_frac']:.2f}xcap)": ({"kind": "t1_hurdle", "hurdle": h1["hurdle"]}, h1["metrics"]),
            "Task2 confidence-sized (continuous)": ({"kind": "t2_continuous"}, compute_pnl_metrics(signal2, actual_return)),
            f"Task2 hurdle ({h2['hurdle_frac']:.2f}xcap)": ({"kind": "t2_hurdle", "hurdle": h2["hurdle"]}, h2["metrics"]),
        }
        name, (strategy, metrics) = max(candidates.items(), key=lambda kv: kv[1][1]["sharpe"])
        strategy["name"] = name
        artifact["tickers"][ticker] = {
            "strategy": strategy,
            "val_metrics": {k: v for k, v in metrics.items() if k != "equity_curve"},
            "t1": {"name": t1["best_model_name"], "model": m1["model"],
                   "features": [t1["feature_cols"][i] for i in t1["feature_idx"]]},
            "t2": {"name": t2["best_model_name"], "model": m2["model"],
                   "features": [t2["feature_cols"][i] for i in t2["feature_idx"]]},
        }
        print(f"{ticker}: {name} | T1={t1['best_model_name']} T2={t2['best_model_name']} | "
              f"val Sharpe={metrics['sharpe']:.2f} return={metrics['total_return_pct']:.2f}%")
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT)
    print(f"Saved {ARTIFACT}")


# --------------------------------------------------------------------------------------
# daily run
# --------------------------------------------------------------------------------------
def load_history(ticker: str, use_yahoo: bool = True) -> pd.DataFrame:
    """Shared CSV history + newer Yahoo Finance daily bars (dividend-adjusted, like the CSV)."""
    raw = pd.read_csv(config.RAW_DATA_DIR / config.RAW_FILENAME_TEMPLATE.format(ticker=ticker), parse_dates=["Date"])
    raw = raw[["Date", "Adj Close", "Close", "High", "Low", "Open", "Volume"]]
    if use_yahoo:
        import yfinance as yf
        yf_df = yf.download(f"{ticker}.BK", period="120d", interval="1d", progress=False, auto_adjust=True)
        if yf_df is None or yf_df.empty:
            raise RuntimeError(f"Yahoo Finance returned no data for {ticker}.BK")
        if isinstance(yf_df.columns, pd.MultiIndex):
            yf_df.columns = [c[0] for c in yf_df.columns]
        yf_df = yf_df.reset_index()[["Date", "Close", "High", "Low", "Open", "Volume"]]
        yf_df["Date"] = pd.to_datetime(yf_df["Date"]).dt.tz_localize(None).dt.normalize()
        yf_df["Adj Close"] = yf_df["Close"]
        raw = pd.concat([raw, yf_df[yf_df["Date"] > raw["Date"].max()]], ignore_index=True)
    return raw.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)


def market_open_now() -> bool:
    bkk = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=7)
    minutes = bkk.hour * 60 + bkk.minute
    return bkk.weekday() < 5 and 10 * 60 <= minutes <= 16 * 60 + 40


def action_for(prev: float, target: float) -> str:
    if abs(target - prev) < 1e-9:
        return "hold"
    if target > prev:
        return "cover" if prev < 0 and target <= 0 else "buy"
    return "sell" if prev > 0 and target >= 0 else "short"


def settle(prev, prefix: str, target: float, day_ret, close: float):
    """Settle yesterday's position (columns with `prefix`) at today's close and pay the cost of
    moving to `target`. Returns (prev_pos, gross, cost, net, equity_gross, equity_net)."""
    def col(name, default):
        v = prev.get(prefix + name) if prev is not None else None
        return default if v is None or v == "" or pd.isna(v) else float(v)
    prev_pos = col("Target_Position", 0.0)
    eq_g, eq_n = col("Equity_Gross", 1.0), col("Equity_Net", 1.0)
    gross = prev_pos * day_ret if day_ret is not None else None
    if gross is not None:
        eq_g *= 1 + gross
    cost = abs(target - prev_pos) * (COMMISSION_PCT + TICK / 2 / close * 100) / 100
    net = (gross or 0.0) - cost
    eq_n *= 1 + net
    return prev_pos, gross, cost, net, eq_g, eq_n


def run_daily(use_yahoo: bool = True):
    if use_yahoo and market_open_now():
        print("SET is open: the latest Yahoo bar is intraday, not the close. Run after 16:45 ICT.")
        return
    artifact = joblib.load(ARTIFACT)
    log = pd.read_csv(DECISIONS_CSV, dtype={"Bar_Date": str}) if DECISIONS_CSV.exists() else pd.DataFrame(columns=DECISION_COLUMNS)
    new_rows = []
    for ticker, art in artifact["tickers"].items():
        hist = build_features(load_history(ticker, use_yahoo))
        last = hist.iloc[-1]
        bar_date = last["Date"].strftime("%Y-%m-%d")
        mine = log[log["Ticker"] == ticker]
        if (mine["Bar_Date"] == bar_date).any():
            print(f"{ticker}: {bar_date} already decided, skipping.")
            continue

        x1 = last[art["t1"]["features"]].to_numpy(dtype=float).reshape(1, -1)
        x2 = last[art["t2"]["features"]].to_numpy(dtype=float).reshape(1, -1)
        if np.isnan(x1).any() or np.isnan(x2).any():
            raise RuntimeError(f"{ticker}: NaN features on {bar_date} (not enough history?)")
        pred_return = float(art["t1"]["model"].predict(x1)[0])
        proba_up = float(art["t2"]["model"].predict_proba(x2)[0, 1])
        signal, target = position_for(art["strategy"], pred_return, proba_up)
        close = float(last["Close"])

        prev = mine.iloc[-1] if len(mine) else None
        day_ret = close / float(prev["Close"]) - 1 if prev is not None else None
        ls = settle(prev, "", target, day_ret, close)                 # long + short (ploy-v2 as-is)
        lo = settle(prev, "LO_", max(0.0, target), day_ret, close)    # long-only
        prev_pos, gross, cost, net, eq_g, eq_n = ls

        row = {
            "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Ticker": ticker, "Bar_Date": bar_date, "Close": round(close, 4),
            "Strategy": art["strategy"]["name"], "T1_Model": art["t1"]["name"], "T2_Model": art["t2"]["name"],
            "Pred_Return_%": round(pred_return * 100, 4), "Proba_Up": round(proba_up, 4),
            "Signal": round(signal, 6), "Prev_Position": round(prev_pos, 4), "Target_Position": round(target, 4),
            "Action": action_for(prev_pos, target),
            "Prev_Bar_Date": prev["Bar_Date"] if prev is not None else "",
            "Day_Return_%": round(day_ret * 100, 4) if day_ret is not None else "",
            "Gross_PnL_%": round(gross * 100, 4) if gross is not None else "",
            "Cost_%": round(cost * 100, 4), "Net_PnL_%": round(net * 100, 4),
            "Equity_Gross": round(eq_g, 6), "Equity_Net": round(eq_n, 6),
            "LO_Prev_Position": round(lo[0], 4), "LO_Target_Position": round(max(0.0, target), 4),
            "LO_Action": action_for(lo[0], max(0.0, target)),
            "LO_Gross_PnL_%": round(lo[1] * 100, 4) if lo[1] is not None else "",
            "LO_Cost_%": round(lo[2] * 100, 4), "LO_Net_PnL_%": round(lo[3] * 100, 4),
            "LO_Equity_Gross": round(lo[4], 6), "LO_Equity_Net": round(lo[5], 6),
        }
        new_rows.append(row)
        print(f"{ticker} {bar_date}: {row['Strategy']} | pred {row['Pred_Return_%']:+.3f}% P(up)={proba_up:.3f} "
              f"-> position {prev_pos:+.2f} -> {target:+.2f} ({row['Action']}) | equity net {eq_n:.4f} "
              f"| long-only {lo[0]:+.2f} -> {max(0.0, target):+.2f} ({row['LO_Action']}) equity net {lo[5]:.4f}")

    if new_rows:
        out = pd.concat([log, pd.DataFrame(new_rows, columns=DECISION_COLUMNS)], ignore_index=True)
        DECISIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(DECISIONS_CSV, index=False)
        print(f"Logged {len(new_rows)} Task 4 decisions -> {DECISIONS_CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ploy-v2 Task 4 live paper trading")
    ap.add_argument("--train", action="store_true", help="fit + freeze models/strategy into models/task4_live.pkl")
    ap.add_argument("--offline", action="store_true", help="use only the shared CSV (no Yahoo Finance), for testing")
    args = ap.parse_args()
    train() if args.train else run_daily(use_yahoo=not args.offline)
