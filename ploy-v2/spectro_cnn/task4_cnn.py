"""
Task 4 on top of the CNN's Task 1 / Task 2 predictions -- same decision layer as the ML
branch (src/train_task4_trading.py): same strategy families, same cost model
(src/backtest.py simulate), selection on VAL by net return, applied once to TEST.
Nothing in the rules is changed; only the prediction source is the CNN.

The ML branch's published numbers (results/task4_trading_results.csv) are read for the
side-by-side comparison; they are not recomputed.

Usage:
    python spectro_cnn/task4_cnn.py [--mode team|strict] [--ticker ADVANC] [--seeds 5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import config  # noqa: E402
from backtest import simulate  # noqa: E402
from train_task4_trading import (MODES, NO_TRADE, label, plot_equity_curves, positions,  # noqa: E402
                                 select_on_val, split_inputs)
from train_cnn import run  # noqa: E402

RESULTS = HERE / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="team", choices=["team", "strict"])
    ap.add_argument("--ticker", default="ADVANC")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--pool_t", type=int, default=8)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    out = run(a.ticker, a.mode, a.seeds, verbose=True, pool_t=a.pool_t)
    t1, t2 = out["t1"], out["t2"]
    val = split_inputs(t1, t2, "val")
    test = split_inputs(t1, t2, "test", cap1=val["cap1"])      # cap from val, never from test
    print(f"\n=== {a.ticker} / {a.mode} -- Task 4 with CNN predictions | val {len(val['dates'])} days, test {len(test['dates'])} days ===")

    rows, md = [], [f"# Task 4 with CNN predictions -- {a.ticker} ({a.mode} split)\n",
                    "Same rules as the ML branch: costs = commission + VAT + half-tick spread; "
                    "strategy chosen on val by net return, applied once to test. Chosen strategy marked with *.\n"]
    test_curves = {}
    for mode_name, long_only in MODES.items():
        pick = select_on_val(val, long_only)
        md += [f"\n## {a.ticker} -- {mode_name}\n",
               "| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for family in ["Buy & Hold"] + list(pick["params"]):
            param = pick["params"].get(family)
            name = label(family, param)
            chosen = family == pick["chosen"]
            for split_name, data in (("val", val), ("test", test)):
                pos = positions(family, param, data["pred_return"], data["proba_up"], val["cap1"])
                m = simulate(pos, data["actual_return"], data["close"], long_only)
                rows.append({"Ticker": a.ticker, "Source": f"CNN ({a.mode}, pool_t={a.pool_t})", "Mode": mode_name, "Strategy": name,
                             "Chosen_On_Val": chosen, "Split": split_name, "Round_Trips": m["round_trips"],
                             "Active_Days": m["active_days"], "Win_Rate_%": round(m["win_rate_pct"], 2),
                             "Gross_Return_%": round(m["gross_return_pct"], 2), "Net_Return_%": round(m["net_return_pct"], 2),
                             "Total_Cost_%": round(m["total_cost_pct"], 2), "Sharpe_Net": round(m["sharpe_net"], 2),
                             "Max_DD_Net_%": round(m["max_drawdown_net_pct"], 2)})
                wr = "-" if np.isnan(m["win_rate_pct"]) else f"{m['win_rate_pct']:.1f}%"
                md.append(f"| {'*' if chosen else ''}{name} | {split_name} | {m['round_trips']} | {m['active_days']} | {wr} | "
                          f"{m['gross_return_pct']:+.2f}% | **{m['net_return_pct']:+.2f}%** | {m['total_cost_pct']:.2f}% | "
                          f"{m['sharpe_net']:.2f} | {m['max_drawdown_net_pct']:.2f}% |")
                if split_name == "test" and long_only and (chosen or family == "Buy & Hold"):
                    test_curves[("* " if chosen else "") + name] = m["equity_net"]
        v, t = [r for r in rows if r["Mode"] == mode_name and r["Chosen_On_Val"]][-2:]
        print(f"  [{mode_name:12s}] chosen on val: {v['Strategy']:28s} val net {v['Net_Return_%']:+7.2f}% -> "
              f"TEST net {t['Net_Return_%']:+7.2f}% (gross {t['Gross_Return_%']:+.2f}%, {t['Round_Trips']} round trips)")

    # ---- side-by-side with the ML branch (read from its published CSV) ----
    ml_path = config.RESULTS_DIR / "task4_trading_results.csv"
    if ml_path.exists():
        ml = pd.read_csv(ml_path)
        ml = ml[(ml["Ticker"] == a.ticker) & (ml["Split"] == "test") & (ml["Chosen_On_Val"])]
        cnn = pd.DataFrame(rows)
        cnn = cnn[(cnn["Split"] == "test") & (cnn["Chosen_On_Val"])]
        bh = pd.DataFrame(rows)
        bh = bh[(bh["Strategy"] == "Buy & Hold") & (bh["Split"] == "test") & (bh["Mode"] == "Long only")]
        md += ["\n## Side by side on TEST (strategy chosen on val)\n",
               "| Mode | ML branch: strategy | ML net | CNN branch: strategy | CNN net | Buy & Hold net |", "|---|---|---|---|---|---|"]
        for mode_name in MODES:
            e = ml[ml["Mode"] == mode_name].iloc[0]
            c = cnn[cnn["Mode"] == mode_name].iloc[0]
            md.append(f"| {mode_name} | {e['Strategy']} | {e['Net_Return_%']:+.2f}% | {c['Strategy']} | "
                      f"{c['Net_Return_%']:+.2f}% | {bh.iloc[0]['Net_Return_%']:+.2f}% |")

    tag = f"{a.ticker}_{a.mode}_pool{a.pool_t}"
    pd.DataFrame(rows).to_csv(RESULTS / f"task4_cnn_{tag}_results.csv", index=False)
    (RESULTS / f"task4_cnn_{tag}_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plot_equity_curves(f"{a.ticker} CNN ({a.mode})", test["dates"], test_curves, RESULTS / f"task4_cnn_{tag}_equity.png")
    out["results"].to_csv(RESULTS / f"cnn_{tag}_tasks123.csv", index=False)
    out["predictions"].to_csv(RESULTS / f"cnn_{tag}_predictions.csv", index=False)
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
