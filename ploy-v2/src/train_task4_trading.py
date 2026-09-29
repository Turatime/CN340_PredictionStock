"""
Task 4: turn Task 1 (price) and Task 2 (direction) predictions into an
actual trading signal -- HOW MUCH to buy or sell, not just up/down.

This is NOT a new model trained from scratch: it's a decision layer built
on top of the winning Task 1 and Task 2 models (best algorithm per ticker
on val, from train_task1_price.py / train_task2_direction.py).

Strategy families (position = fraction of capital, 0 = flat):

  Task 1 signal (predicted % return):
      return-sized : position = clip(pred_return / cap, -1, 1)
                     cap = 90th percentile of |pred_return| on VAL
      hurdle       : full position in the predicted direction when
                     |pred_return| >= f x cap, otherwise flat
  Task 2 signal (P(up)):
      confidence-sized : position = (P(up) - 0.5) * 2
      hurdle           : full position when |(P(up) - 0.5) * 2| >= f
  No trade : stay flat (chosen when no strategy beats its own costs)
  Buy & Hold : benchmark only

What changed vs the first version (see TASK4_PLAN.md, step 1):
  * Costs: commission + VAT + half a SET tick of spread on every change of
    position (src/backtest.py simulate()). Gross and net are reported side
    by side.
  * Long-only is the default (SET cash accounts cannot short); long+short
    is still reported for comparison.
  * Selection happens on VAL only (hurdle f per family, then the best
    family), by NET return after costs, no minimum number of trades.
    The chosen settings are then applied ONCE to the TEST set.
  * "Trades" are real round trips (open -> close), separate from the number
    of days in the market.
  * Reproducibility: all models use config.RANDOM_STATE; the library
    versions of the run are written to results/task4_environment.txt.
    Same environment -> bit-identical results. Different library versions
    or platforms (BLAS) can change the MLP / XGBoost fits, so use the
    pinned <repo>/requirements.txt (Python 3.12) for official numbers.

Outputs (results/):
  task4_trading_results.csv   every strategy x mode x split (val/test)
  task4_trading_summary.md    gross vs net tables for the report
  task4_equity_curve_{T}.png  test-set net equity (long-only) vs Buy & Hold
  task4_environment.txt       Python / library versions of this run

Usage:
    python src/prepare_dataset.py
    python src/train_task4_trading.py
"""

import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from backtest import compute_pnl_metrics, simulate
from train_task1_price import train_and_evaluate as run_task1
from train_task2_direction import train_and_evaluate as run_task2

# --- legacy (idealized, Sharpe-based) selection: kept because live_task4.py imports it ---
HURDLE_FRACTIONS = [0.0, 0.25, 0.5, 0.75]
MIN_TRADES = 20


def best_hurdle_strategy(raw_signal: np.ndarray, actual_return: np.ndarray, cap: float):
    """LEGACY (used by live_task4.py --train): sweeps HURDLE_FRACTIONS * cap,
    full-size position when active, best idealized Sharpe with >= MIN_TRADES
    active days. The report now uses select_on_val() below instead."""
    best = None
    for frac in HURDLE_FRACTIONS:
        hurdle = frac * cap
        position = np.where(np.abs(raw_signal) >= hurdle, np.sign(raw_signal), 0.0)
        metrics = compute_pnl_metrics(position, actual_return)
        if metrics["n_trades"] < MIN_TRADES:
            continue
        if best is None or metrics["sharpe"] > best["metrics"]["sharpe"]:
            best = {"hurdle_frac": frac, "hurdle": hurdle, "metrics": metrics}
    if best is None:
        position = np.sign(raw_signal)
        best = {"hurdle_frac": 0.0, "hurdle": 0.0, "metrics": compute_pnl_metrics(position, actual_return)}
    return best


# --- realistic selection (costs, chosen on val, applied to test) -----------------------
HURDLE_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]  # x cap (Task 2: only <= 1.0 makes sense)
MODES = {"Long only": True, "Long + Short": False}
NO_TRADE = "No trade"


def positions(family: str, param: float, pred_return, proba_up, cap1: float) -> np.ndarray:
    """Target positions for one strategy. `cap1` always comes from VAL."""
    if family == NO_TRADE:
        return np.zeros_like(pred_return, dtype=float)
    if family == "Buy & Hold":
        return np.ones_like(pred_return, dtype=float)
    if family == "Task1 return-sized":
        return np.clip(pred_return / cap1, -1, 1)
    if family == "Task1 hurdle":
        return np.where(np.abs(pred_return) >= param * cap1, np.sign(pred_return), 0.0)
    signal2 = (proba_up - 0.5) * 2
    if family == "Task2 confidence-sized":
        return signal2
    if family == "Task2 hurdle":
        return np.where(np.abs(signal2) >= param, np.sign(signal2), 0.0)
    raise ValueError(family)


def select_on_val(val: dict, long_only: bool) -> dict:
    """Picks the hurdle of each hurdle family, then the best family overall,
    by NET return on val. Returns {family: param} plus the overall pick."""
    def net(family, param=None):
        pos = positions(family, param, val["pred_return"], val["proba_up"], val["cap1"])
        return simulate(pos, val["actual_return"], val["close"], long_only)["net_return_pct"]

    params = {NO_TRADE: None, "Task1 return-sized": None, "Task2 confidence-sized": None}
    params["Task1 hurdle"] = max(HURDLE_GRID, key=lambda f: net("Task1 hurdle", f))
    params["Task2 hurdle"] = max([f for f in HURDLE_GRID if f <= 1.0], key=lambda f: net("Task2 hurdle", f))
    chosen = max(params, key=lambda fam: net(fam, params[fam]))
    return {"params": params, "chosen": chosen}


def label(family: str, param) -> str:
    if param is None:
        return family
    if family == "Task2 hurdle":
        return f"{family} (|signal|>={param:.2f})"
    return f"{family} ({param:.2f}xcap)"


def split_inputs(t1: dict, t2: dict, split: str, cap1: float | None = None) -> dict:
    """Aligned arrays for one split, using the winning Task 1 / Task 2 models."""
    if split == "val":
        dates, close, price = t1["dates"], t1["close_val"], t1["actual_price"]
        pred_return = t1["models"][t1["best_model_name"]]["pred_return"]
        proba_up = t2["models"][t2["best_model_name"]]["proba_up"]
        assert list(t1["dates"]) == list(t2["dates"]), "Task 1 / Task 2 val dates must line up"
    else:
        a, b = t1["test"], t2["test"]
        dates, close, price = a["dates"], a["close"], a["actual_price"]
        pred_return = a["pred_return"][t1["best_model_name"]]
        proba_up = b["proba_up"][t2["best_model_name"]]
        assert list(a["dates"]) == list(b["dates"]), "Task 1 / Task 2 test dates must line up"
    if cap1 is None:
        cap1 = float(np.percentile(np.abs(pred_return), 90))
    return {"dates": dates, "close": close, "actual_return": (price - close) / close,
            "pred_return": pred_return, "proba_up": proba_up, "cap1": cap1}


def plot_equity_curves(ticker: str, dates, curves: dict, out_path: Path):
    plt.figure(figsize=(10, 5))
    for name, curve in curves.items():
        plt.plot(dates, curve, label=name)
    plt.axhline(1.0, color="grey", lw=0.8, ls=":")
    plt.title(f"{ticker} -- Task 4 equity on TEST (after costs, strategy chosen on val)")
    plt.xlabel("Date")
    plt.ylabel("Equity (starting = 1.0)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def write_environment(path: Path):
    import sklearn, xgboost  # noqa: E401
    lines = [f"python      {platform.python_version()} ({platform.system()} {platform.machine()})",
             f"numpy       {np.__version__}", f"pandas      {pd.__version__}",
             f"scikit-learn {sklearn.__version__}", f"xgboost     {xgboost.__version__}",
             f"matplotlib  {matplotlib.__version__}", f"random_state {config.RANDOM_STATE}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows, md = [], ["# Task 4 -- trading signal results (after costs)\n",
                    "Selection on val (net return after commission + VAT + half-tick spread), "
                    "applied once to test. Chosen strategy marked with *.\n"]

    for ticker in config.TICKERS:
        t1, t2 = run_task1(ticker), run_task2(ticker)
        val = split_inputs(t1, t2, "val")
        test = split_inputs(t1, t2, "test", cap1=val["cap1"])  # cap from val, never from test
        print(f"\n=== {ticker} -- Task 4 (trading signal) ===")
        print(f"Task 1 winner: {t1['best_model_name']}, Task 2 winner: {t2['best_model_name']} | "
              f"val {len(val['dates'])} days, test {len(test['dates'])} days")

        test_curves = {}
        for mode, long_only in MODES.items():
            pick = select_on_val(val, long_only)
            md += [f"\n## {ticker} -- {mode}\n",
                   "| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            families = ["Buy & Hold"] + list(pick["params"])
            for family in families:
                param = pick["params"].get(family)
                name = label(family, param)
                chosen = family == pick["chosen"]
                for split_name, data in (("val", val), ("test", test)):
                    pos = positions(family, param, data["pred_return"], data["proba_up"], val["cap1"])
                    m = simulate(pos, data["actual_return"], data["close"], long_only)
                    rows.append({
                        "Ticker": ticker, "Mode": mode, "Strategy": name, "Chosen_On_Val": chosen,
                        "Split": split_name, "Round_Trips": m["round_trips"], "Active_Days": m["active_days"],
                        "Position_Changes": m["position_changes"], "Win_Rate_%": round(m["win_rate_pct"], 2),
                        "Gross_Return_%": round(m["gross_return_pct"], 2), "Net_Return_%": round(m["net_return_pct"], 2),
                        "Total_Cost_%": round(m["total_cost_pct"], 2), "Sharpe_Gross": round(m["sharpe_gross"], 2),
                        "Sharpe_Net": round(m["sharpe_net"], 2), "Max_DD_Net_%": round(m["max_drawdown_net_pct"], 2),
                    })
                    wr = "-" if np.isnan(m["win_rate_pct"]) else f"{m['win_rate_pct']:.1f}%"
                    md.append(f"| {'*' if chosen else ''}{name} | {split_name} | {m['round_trips']} | {m['active_days']} | "
                              f"{wr} | {m['gross_return_pct']:+.2f}% | **{m['net_return_pct']:+.2f}%** | "
                              f"{m['total_cost_pct']:.2f}% | {m['sharpe_net']:.2f} | {m['max_drawdown_net_pct']:.2f}% |")
                    if split_name == "test" and long_only and (chosen or family == "Buy & Hold"):
                        test_curves[("* " if chosen else "") + name] = m["equity_net"]
            chosen_row = [r for r in rows if r["Ticker"] == ticker and r["Mode"] == mode and r["Chosen_On_Val"]]
            v, t = chosen_row[-2], chosen_row[-1]
            print(f"  [{mode:12s}] chosen on val: {v['Strategy']:28s} val net {v['Net_Return_%']:+7.2f}% "
                  f"(gross {v['Gross_Return_%']:+.2f}%) -> TEST net {t['Net_Return_%']:+7.2f}% "
                  f"(gross {t['Gross_Return_%']:+.2f}%, {t['Round_Trips']} round trips)")
        bh = [r for r in rows if r["Ticker"] == ticker and r["Strategy"] == "Buy & Hold" and r["Mode"] == "Long only"]
        print(f"  Buy & Hold: val net {bh[0]['Net_Return_%']:+.2f}%, TEST net {bh[1]['Net_Return_%']:+.2f}%")

        plot_path = config.RESULTS_DIR / f"task4_equity_curve_{ticker}.png"
        plot_equity_curves(ticker, test["dates"], test_curves, plot_path)

    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "task4_trading_results.csv", index=False)
    (config.RESULTS_DIR / "task4_trading_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_environment(config.RESULTS_DIR / "task4_environment.txt")
    print(f"\nSaved: {config.RESULTS_DIR / 'task4_trading_results.csv'}, task4_trading_summary.md, "
          f"task4_equity_curve_*.png, task4_environment.txt")


if __name__ == "__main__":
    main()
