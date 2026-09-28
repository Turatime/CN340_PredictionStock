"""
Task 4: turn Task 1 (price) and Task 2 (direction) predictions into an
actual trading signal -- HOW MUCH to buy or sell, not just up/down.

This is NOT a new model trained from scratch: it's a decision layer built
on top of the winning Task 1 and Task 2 models (highest-scoring algorithm
per ticker on val, from train_task1_price.py / train_task2_direction.py).
Evaluated on val only, same as every other task so far -- test is still
untouched.

Two signal sources, each turned into a CONTINUOUS position size in
[-1, +1] (fraction of capital long/short) plus a simpler on/off variant
with a hurdle/confidence threshold (a small sweep, best Sharpe with at
least 20 active trades wins):

  Task 1 signal (predicted % return):
      position = clip(predicted_return / cap, -1, 1)
      cap = 90th percentile of |predicted_return| on val, so the biggest
      predicted moves get close to full position and small/near-zero
      predictions size down toward flat.

  Task 2 signal (predicted P(up)):
      position = (P(up) - 0.5) * 2
      i.e. a coin-flip probability (0.5) means flat, and full confidence
      in either direction means a full position that way.

Both are backtested as idealized daily-rebalanced strategies (no
commission/spread/slippage -- see src/backtest.py) against a Buy & Hold
benchmark.

Usage:
    python src/train_task4_trading.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from backtest import buy_and_hold_metrics, compute_pnl_metrics
from train_task1_price import train_and_evaluate as run_task1
from train_task2_direction import train_and_evaluate as run_task2

HURDLE_FRACTIONS = [0.0, 0.25, 0.5, 0.75]  # fraction of the sizing cap / confidence range
MIN_TRADES = 20


def best_hurdle_strategy(raw_signal: np.ndarray, actual_return: np.ndarray, cap: float):
    """Sweeps HURDLE_FRACTIONS * cap as an on/off threshold on |raw_signal|;
    position is then full-size (+1/-1) whenever active. Picks the hurdle
    with the best Sharpe among those with >= MIN_TRADES active days."""
    best = None
    for frac in HURDLE_FRACTIONS:
        hurdle = frac * cap
        position = np.where(np.abs(raw_signal) >= hurdle, np.sign(raw_signal), 0.0)
        metrics = compute_pnl_metrics(position, actual_return)
        if metrics["n_trades"] < MIN_TRADES:
            continue
        if best is None or metrics["sharpe"] > best["metrics"]["sharpe"]:
            best = {"hurdle_frac": frac, "hurdle": hurdle, "metrics": metrics}
    if best is None:  # fallback: no threshold met MIN_TRADES, just use "always active"
        position = np.sign(raw_signal)
        best = {"hurdle_frac": 0.0, "hurdle": 0.0, "metrics": compute_pnl_metrics(position, actual_return)}
    return best


def plot_equity_curves(ticker: str, dates: np.ndarray, curves: dict, out_path: Path):
    plt.figure(figsize=(10, 5))
    for label, curve in curves.items():
        plt.plot(dates, curve, label=label)
    plt.title(f"{ticker} -- Task 4 idealized equity curves (val set, no costs)")
    plt.xlabel("Date")
    plt.ylabel("Equity (starting = 1.0)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for ticker in config.TICKERS:
        t1 = run_task1(ticker)
        t2 = run_task2(ticker)

        assert list(t1["dates"]) == list(t2["dates"]), "Task 1 / Task 2 val dates must line up"

        dates = t1["dates"]
        close_val = t1["close_val"]
        actual_price = t1["actual_price"]
        actual_return = (actual_price - close_val) / close_val

        print(f"\n=== {ticker} -- Task 4 (trading signal) ===")
        print(f"using Task 1 winner: {t1['best_model_name']}, Task 2 winner: {t2['best_model_name']}")

        # --- Buy & Hold benchmark -------------------------------------------
        bh = buy_and_hold_metrics(actual_return)

        # --- Task 1 signal: predicted return -> position size ----------------
        pred_return = t1["models"][t1["best_model_name"]]["pred_return"]
        cap1 = np.percentile(np.abs(pred_return), 90)
        position_t1_continuous = np.clip(pred_return / cap1, -1, 1)
        m_t1_continuous = compute_pnl_metrics(position_t1_continuous, actual_return)
        best_t1_hurdle = best_hurdle_strategy(pred_return, actual_return, cap1)

        # --- Task 2 signal: P(up) -> position size ---------------------------
        proba_up = t2["models"][t2["best_model_name"]]["proba_up"]
        signal_t2 = (proba_up - 0.5) * 2  # -1..+1
        position_t2_continuous = signal_t2
        m_t2_continuous = compute_pnl_metrics(position_t2_continuous, actual_return)
        best_t2_hurdle = best_hurdle_strategy(signal_t2, actual_return, cap=1.0)

        strategies = {
            "Buy & Hold": bh,
            "Task1 return-sized (continuous)": m_t1_continuous,
            f"Task1 hurdle ({best_t1_hurdle['hurdle_frac']:.2f}xcap)": best_t1_hurdle["metrics"],
            "Task2 confidence-sized (continuous)": m_t2_continuous,
            f"Task2 hurdle ({best_t2_hurdle['hurdle_frac']:.2f}xcap)": best_t2_hurdle["metrics"],
        }

        for name, m in strategies.items():
            print(
                f"  {name:38s} trades={m['n_trades']:3d}  win_rate={m['win_rate_pct']:5.1f}%  "
                f"total_return={m['total_return_pct']:7.2f}%  Sharpe={m['sharpe']:5.2f}  "
                f"maxDD={m['max_drawdown_pct']:6.2f}%"
            )
            summary_rows.append({
                "Ticker": ticker,
                "Strategy": name,
                "N_Trades": m["n_trades"],
                "Win_Rate_%": m["win_rate_pct"],
                "Total_Return_%": m["total_return_pct"],
                "Sharpe": m["sharpe"],
                "Max_Drawdown_%": m["max_drawdown_pct"],
            })

        plot_path = config.RESULTS_DIR / f"task4_equity_curve_{ticker}.png"
        plot_equity_curves(ticker, dates, {name: m["equity_curve"] for name, m in strategies.items()}, plot_path)
        print(f"  saved equity curve plot: {plot_path}")

    summary_df = pd.DataFrame(summary_rows)
    out_path = config.RESULTS_DIR / "task4_trading_val_results.csv"
    summary_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
