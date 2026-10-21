"""
Task 4 (trading signal), rebuilt on top of the 3-Fold Rolling
Walk-Forward Validation results (src/wfv.py) instead of the single
fixed val split -- per the team's new WFV agreement.

Each fold's Task 1 / Task 2 winning model produces BLIND out-of-sample
predictions on that fold's test year (2024, 2025, 2026). Concatenated in
order, these form one continuous ~650-trading-day out-of-sample signal
series (2024-01 through 2026-08) -- never used for fitting or tuning
anything, exactly like the feature-pruning branch's reported OOS window.
The same position-sizing signals as before (continuous + best-hurdle) are
backtested against Buy & Hold over that whole continuous period.

Usage:
    python src/train_task4_wfv.py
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
from backtest import DEFAULT_COST_PER_TURNOVER, buy_and_hold_metrics, compute_pnl_metrics
from wfv import run_task1_wfv, run_task2_wfv

HURDLE_FRACTIONS = [0.0, 0.25, 0.5, 0.75]
MIN_TRADES = 20
COST_PER_TURNOVER = DEFAULT_COST_PER_TURNOVER  # ~0.15% per unit of position change -- see backtest.py


def concat_fold_predictions(fold_results: list[dict], keys: list[str]) -> dict:
    """Concatenates the given underscore-prefixed prediction arrays across
    all folds, in fold order (already chronological: 2024, 2025, 2026)."""
    out = {}
    for key in keys:
        out[key] = np.concatenate([r[f"_{key}"] for r in fold_results])
    return out


def concat_fold_thresholds(fold_results: list[dict]) -> np.ndarray:
    """Broadcasts each fold's tuned decision threshold (from
    wfv.run_task2_wfv's inner-val F1 sweep) across that fold's test rows,
    concatenated in fold order."""
    return np.concatenate([np.full(len(r["_dates"]), r["threshold"]) for r in fold_results])


def concat_fold_inner_thresholds(fold_results: list[dict]) -> np.ndarray:
    """Same as concat_fold_thresholds, but broadcast across each fold's
    INNER-val rows instead (used only for picking the hurdle fraction,
    never for the reported test metrics)."""
    return np.concatenate([np.full(len(r["_inner_proba_up"]), r["threshold"]) for r in fold_results])


def apply_hurdle(raw_signal: np.ndarray, actual_return: np.ndarray, hurdle_value: float, cost_per_turnover: float = 0.0) -> dict:
    """Applies an ALREADY-CHOSEN hurdle value (never selected using this
    same raw_signal/actual_return pair) and reports the resulting P&L
    metrics."""
    position = np.where(np.abs(raw_signal) >= hurdle_value, np.sign(raw_signal), 0.0)
    return compute_pnl_metrics(position, actual_return, cost_per_turnover)


def best_hurdle_strategy(raw_signal: np.ndarray, actual_return: np.ndarray, cap: float, cost_per_turnover: float = 0.0):
    """Picks the hurdle fraction with the best COST-ADJUSTED Sharpe -- the
    cost model is applied here too (not just at final reporting) so a
    hurdle isn't picked as "best" only because the idealized, no-cost
    backtest ignored how much it churns positions."""
    best = None
    for frac in HURDLE_FRACTIONS:
        hurdle = frac * cap
        position = np.where(np.abs(raw_signal) >= hurdle, np.sign(raw_signal), 0.0)
        metrics = compute_pnl_metrics(position, actual_return, cost_per_turnover)
        if metrics["n_trades"] < MIN_TRADES:
            continue
        if best is None or metrics["sharpe"] > best["metrics"]["sharpe"]:
            best = {"hurdle_frac": frac, "metrics": metrics}
    if best is None:
        position = np.sign(raw_signal)
        best = {"hurdle_frac": 0.0, "metrics": compute_pnl_metrics(position, actual_return, cost_per_turnover)}
    return best


def plot_equity_curves(ticker: str, dates: np.ndarray, curves: dict, out_path: Path):
    plt.figure(figsize=(11, 5))
    for label, curve in curves.items():
        plt.plot(dates, curve, label=label)
    for year_start in ["2025-01-01", "2026-01-01"]:
        plt.axvline(pd.Timestamp(year_start), color="gray", linestyle=":", linewidth=1)
    plt.title(f"{ticker} -- Task 4 WFV equity curve (2024-2026 OOS, ~{COST_PER_TURNOVER*100:.2f}% cost/turnover)")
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
        t1_folds = run_task1_wfv(ticker)
        t2_folds = run_task2_wfv(ticker)

        t1 = concat_fold_predictions(t1_folds, ["dates", "pred_return", "actual_return", "close_today"])
        t2 = concat_fold_predictions(t2_folds, ["dates", "proba_up"])
        t1_inner = concat_fold_predictions(t1_folds, ["inner_pred_return", "inner_actual_return"])
        t2_inner = concat_fold_predictions(t2_folds, ["inner_proba_up", "inner_actual_return"])

        assert list(t1["dates"]) == list(t2["dates"]), "Task 1 / Task 2 OOS dates must line up across folds"

        dates = t1["dates"]
        actual_return = t1["actual_return"]

        print(f"\n=== {ticker} -- Task 4 (WFV trading signal, continuous 2024-2026 OOS) ===")
        print(f"n_days={len(dates)}, Task1 winners/fold={[r['winner'] for r in t1_folds]}, Task2 winners/fold={[r['winner'] for r in t2_folds]}")

        # Every strategy below is reported TWICE: "idealized" (no
        # commission/slippage, the number used to compare signal quality)
        # and "realistic" (same position sequence, but charged
        # COST_PER_TURNOVER on every day the position actually changes --
        # see backtest.py). Hurdle fractions are picked on inner-val using
        # the REALISTIC (cost-aware) Sharpe, so a hurdle that only looked
        # good because it churns the position daily isn't picked as
        # "best" in the first place.
        bh = buy_and_hold_metrics(actual_return)
        bh_real = buy_and_hold_metrics(actual_return, COST_PER_TURNOVER)

        pred_return = t1["pred_return"]
        cap1 = np.percentile(np.abs(t1_inner["inner_pred_return"]), 90)
        m_t1_continuous = compute_pnl_metrics(np.clip(pred_return / cap1, -1, 1), actual_return)
        m_t1_continuous_real = compute_pnl_metrics(np.clip(pred_return / cap1, -1, 1), actual_return, COST_PER_TURNOVER)
        t1_hurdle_pick = best_hurdle_strategy(t1_inner["inner_pred_return"], t1_inner["inner_actual_return"], cap1, COST_PER_TURNOVER)
        t1_hurdle_value = t1_hurdle_pick["hurdle_frac"] * cap1
        best_t1_hurdle = apply_hurdle(pred_return, actual_return, t1_hurdle_value)
        best_t1_hurdle_real = apply_hurdle(pred_return, actual_return, t1_hurdle_value, COST_PER_TURNOVER)

        # Center the confidence signal on each fold's TUNED decision
        # threshold (from the F1 sweep in wfv.run_task2_wfv), not a fixed
        # 0.5 -- that threshold is this model's actual up/down boundary.
        # Distance to the threshold is normalized by the width of whichever
        # side it falls on, so the signal still ranges -1..+1.
        thresholds = concat_fold_thresholds(t2_folds)
        proba_up = t2["proba_up"]
        side_width = np.where(proba_up >= thresholds, 1 - thresholds, thresholds)
        side_width = np.clip(side_width, 1e-6, None)
        signal_t2 = np.clip((proba_up - thresholds) / side_width, -1, 1)
        m_t2_continuous = compute_pnl_metrics(signal_t2, actual_return)
        m_t2_continuous_real = compute_pnl_metrics(signal_t2, actual_return, COST_PER_TURNOVER)

        thresholds_inner = concat_fold_inner_thresholds(t2_folds)
        proba_up_inner = t2_inner["inner_proba_up"]
        side_width_inner = np.where(proba_up_inner >= thresholds_inner, 1 - thresholds_inner, thresholds_inner)
        side_width_inner = np.clip(side_width_inner, 1e-6, None)
        signal_t2_inner = np.clip((proba_up_inner - thresholds_inner) / side_width_inner, -1, 1)
        t2_hurdle_pick = best_hurdle_strategy(signal_t2_inner, t2_inner["inner_actual_return"], cap=1.0, cost_per_turnover=COST_PER_TURNOVER)
        t2_hurdle_value = t2_hurdle_pick["hurdle_frac"]
        best_t2_hurdle = apply_hurdle(signal_t2, actual_return, t2_hurdle_value)
        best_t2_hurdle_real = apply_hurdle(signal_t2, actual_return, t2_hurdle_value, COST_PER_TURNOVER)

        # Blend: average Task 1's (return-size) view with Task 2's
        # (threshold-confidence) view into one combined signal, then run
        # the same hurdle sweep on it (again, chosen on inner-val only).
        # Two independently-trained models agreeing is a stronger signal
        # than either alone, and disagreement (one says up, one says down)
        # should cancel toward 0 rather than trading on a coin flip.
        signal_t1_norm = np.clip(pred_return / cap1, -1, 1)
        signal_blend = np.clip((signal_t1_norm + signal_t2) / 2, -1, 1)
        m_blend_continuous = compute_pnl_metrics(signal_blend, actual_return)
        m_blend_continuous_real = compute_pnl_metrics(signal_blend, actual_return, COST_PER_TURNOVER)

        signal_t1_inner_norm = np.clip(t1_inner["inner_pred_return"] / cap1, -1, 1)
        signal_blend_inner = np.clip((signal_t1_inner_norm + signal_t2_inner) / 2, -1, 1)
        blend_hurdle_pick = best_hurdle_strategy(signal_blend_inner, t2_inner["inner_actual_return"], cap=1.0, cost_per_turnover=COST_PER_TURNOVER)
        blend_hurdle_value = blend_hurdle_pick["hurdle_frac"]
        best_blend_hurdle = apply_hurdle(signal_blend, actual_return, blend_hurdle_value)
        best_blend_hurdle_real = apply_hurdle(signal_blend, actual_return, blend_hurdle_value, COST_PER_TURNOVER)

        strategies = {
            "Buy & Hold": bh,
            "Task1 return-sized (continuous)": m_t1_continuous,
            f"Task1 hurdle ({t1_hurdle_pick['hurdle_frac']:.2f}xcap, picked on inner-val)": best_t1_hurdle,
            "Task2 confidence-sized (continuous)": m_t2_continuous,
            f"Task2 hurdle ({t2_hurdle_pick['hurdle_frac']:.2f}xcap, picked on inner-val)": best_t2_hurdle,
            "Blend T1+T2 (continuous)": m_blend_continuous,
            f"Blend T1+T2 hurdle ({blend_hurdle_pick['hurdle_frac']:.2f}xcap, picked on inner-val)": best_blend_hurdle,
        }
        strategies_real = {
            "Buy & Hold": bh_real,
            "Task1 return-sized (continuous)": m_t1_continuous_real,
            f"Task1 hurdle ({t1_hurdle_pick['hurdle_frac']:.2f}xcap, picked on inner-val)": best_t1_hurdle_real,
            "Task2 confidence-sized (continuous)": m_t2_continuous_real,
            f"Task2 hurdle ({t2_hurdle_pick['hurdle_frac']:.2f}xcap, picked on inner-val)": best_t2_hurdle_real,
            "Blend T1+T2 (continuous)": m_blend_continuous_real,
            f"Blend T1+T2 hurdle ({blend_hurdle_pick['hurdle_frac']:.2f}xcap, picked on inner-val)": best_blend_hurdle_real,
        }

        print(f"  -- idealized (no cost) --")
        for name, m in strategies.items():
            print(
                f"  {name:38s} trades={m['n_trades']:3d}  win_rate={m['win_rate_pct']:5.1f}% (ex-flat {m['win_rate_ex_flat_pct']:5.1f}%)  "
                f"total_return={m['total_return_pct']:7.2f}%  Sharpe={m['sharpe']:5.2f}  maxDD={m['max_drawdown_pct']:6.2f}%"
            )
        print(f"  -- realistic ({COST_PER_TURNOVER*100:.2f}% cost per unit turnover) --")
        for name, m in strategies_real.items():
            print(
                f"  {name:38s} trades={m['n_trades']:3d}  win_rate={m['win_rate_pct']:5.1f}% (ex-flat {m['win_rate_ex_flat_pct']:5.1f}%)  "
                f"total_return={m['total_return_pct']:7.2f}%  Sharpe={m['sharpe']:5.2f}  maxDD={m['max_drawdown_pct']:6.2f}%  "
                f"avg_daily_turnover={m['avg_daily_turnover']:.3f}"
            )
            m_ideal = strategies[name]
            summary_rows.append({
                "Ticker": ticker, "Strategy": name,
                "N_Trades": m_ideal["n_trades"],
                "Win_Rate_%": m_ideal["win_rate_pct"],
                "Win_Rate_ExFlat_%": m_ideal["win_rate_ex_flat_pct"], "N_Flat_Days": m_ideal["n_flat_days"],
                "Total_Return_%": m_ideal["total_return_pct"],
                "Sharpe": m_ideal["sharpe"], "Max_Drawdown_%": m_ideal["max_drawdown_pct"],
                "Total_Return_%_realistic": m["total_return_pct"],
                "Sharpe_realistic": m["sharpe"], "Max_Drawdown_%_realistic": m["max_drawdown_pct"],
                "Avg_Daily_Turnover": m["avg_daily_turnover"],
            })

        plot_path = config.RESULTS_DIR / f"task4_wfv_equity_curve_{ticker}.png"
        plot_equity_curves(
            ticker, dates,
            {f"{name} (realistic)": m["equity_curve"] for name, m in strategies_real.items()},
            plot_path,
        )
        print(f"  saved: {plot_path}")

    out_path = config.RESULTS_DIR / "task4_wfv_trading_results.csv"
    pd.DataFrame(summary_rows).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
