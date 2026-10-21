"""
Task 4 under walk-forward with CNN predictions. Logic copied from the team's
train_task4_wfv.py (vendor_wfv/train_task4_wfv_team.py): same signals, cap1 from inner-val,
hurdle fractions picked on inner-val with cost, same cost per turnover, compared to Buy & Hold
on the same concatenated OOS days. Only the prediction source changes.

Usage: python spectro_cnn/task4_wfv_cnn.py [--embargo 5|63]
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "src", HERE, HERE / "vendor_wfv"):
    sys.path.insert(0, str(p))
import backtest_wfv  # noqa: E402
import wfv_team  # noqa: E402
sys.modules["backtest"], sys.modules["wfv"] = backtest_wfv, wfv_team   # the team script imports these names
import train_task4_wfv_team as T  # noqa: E402
from backtest_wfv import DEFAULT_COST_PER_TURNOVER as COST, buy_and_hold_metrics, compute_pnl_metrics  # noqa: E402

RESULTS = HERE / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embargo", type=int, default=5)
    a = ap.parse_args()
    with open(RESULTS / f"wfv_cnn_ADVANC_embargo{a.embargo}_preds.pkl", "rb") as fh:
        R = pickle.load(fh)
    t1f, t2f = R["t1"], R["t2"]
    cat = lambda fs, keys: {k: np.concatenate([r[f"_{k}"] for r in fs]) for k in keys}
    t1 = cat(t1f, ["dates", "pred_return", "actual_return", "close_today"])
    t2 = cat(t2f, ["dates", "proba_up"])
    t1i = cat(t1f, ["inner_pred_return", "inner_actual_return"])
    t2i = cat(t2f, ["inner_proba_up", "inner_actual_return"])
    assert list(t1["dates"]) == list(t2["dates"])
    dates, ar = t1["dates"], t1["actual_return"]
    thr = np.concatenate([np.full(len(r["_dates"]), r["threshold"]) for r in t2f])
    thr_i = np.concatenate([np.full(len(r["_inner_proba_up"]), r["threshold"]) for r in t2f])

    def conf(p, t):
        w = np.clip(np.where(p >= t, 1 - t, t), 1e-6, None)
        return np.clip((p - t) / w, -1, 1)

    cap1 = np.percentile(np.abs(t1i["inner_pred_return"]), 90)
    s1, s2 = np.clip(t1["pred_return"] / cap1, -1, 1), conf(t2["proba_up"], thr)
    s1i, s2i = np.clip(t1i["inner_pred_return"] / cap1, -1, 1), conf(t2i["inner_proba_up"], thr_i)
    sb, sbi = np.clip((s1 + s2) / 2, -1, 1), np.clip((s1i + s2i) / 2, -1, 1)
    h1 = T.best_hurdle_strategy(t1i["inner_pred_return"], t1i["inner_actual_return"], cap1, COST)
    h2 = T.best_hurdle_strategy(s2i, t2i["inner_actual_return"], 1.0, COST)
    hb = T.best_hurdle_strategy(sbi, t2i["inner_actual_return"], 1.0, COST)
    sig = {  # name -> (signal, hurdle value or None)
        "Task1 return-sized (continuous)": (s1, None),
        f"Task1 hurdle ({h1['hurdle_frac']:.2f}xcap, picked on inner-val)": (t1["pred_return"], h1["hurdle_frac"] * cap1),
        "Task2 confidence-sized (continuous)": (s2, None),
        f"Task2 hurdle ({h2['hurdle_frac']:.2f}xcap, picked on inner-val)": (s2, h2["hurdle_frac"]),
        "Blend T1+T2 (continuous)": (sb, None),
        f"Blend T1+T2 hurdle ({hb['hurdle_frac']:.2f}xcap, picked on inner-val)": (sb, hb["hurdle_frac"]),
    }
    strat = {"Buy & Hold": (buy_and_hold_metrics(ar), buy_and_hold_metrics(ar, COST))}
    for name, (s, h) in sig.items():
        if h is None:
            strat[name] = (compute_pnl_metrics(s, ar), compute_pnl_metrics(s, ar, COST))
        else:
            strat[name] = (T.apply_hurdle(s, ar, h), T.apply_hurdle(s, ar, h, COST))
    rows = []
    print(f"=== ADVANC Task 4, CNN under WFV (embargo {a.embargo}), {len(dates)} OOS days ===")
    for name, (mi, mr) in strat.items():
        print(f"  {name:62s} ideal {mi['total_return_pct']:7.2f}%  realistic {mr['total_return_pct']:7.2f}%  Sharpe(real) {mr['sharpe']:5.2f}  trades {mi['n_trades']:3d}  maxDD {mr['max_drawdown_pct']:6.2f}%")
        rows.append({"Ticker": "ADVANC", "Source": f"CNN WFV (embargo {a.embargo})", "Strategy": name, "N_Trades": mi["n_trades"],
                     "Win_Rate_%": mi["win_rate_pct"], "Total_Return_%": mi["total_return_pct"], "Sharpe": mi["sharpe"],
                     "Max_Drawdown_%": mi["max_drawdown_pct"], "Total_Return_%_realistic": mr["total_return_pct"],
                     "Sharpe_realistic": mr["sharpe"], "Max_Drawdown_%_realistic": mr["max_drawdown_pct"],
                     "Avg_Daily_Turnover": mr["avg_daily_turnover"]})
    import json
    long_share = {n: float((np.asarray(sg[0] if h is None else np.where(np.abs(sg[0]) >= h, np.sign(sg[0]), 0.0)) > 0).mean()) for n, (sg, h) in
                  {n: ((v[0],), v[1]) for n, v in sig.items()}.items()}
    json.dump({"dates": [str(pd.Timestamp(d).date()) for d in dates],
               "equity": {n: [round(float(x), 5) for x in m[1]["equity_curve"]] for n, m in strat.items()},
               "long_share": long_share}, open(RESULTS / f"task4_wfv_cnn_ADVANC_embargo{a.embargo}_equity.json", "w"))
    pd.DataFrame(rows).to_csv(RESULTS / f"task4_wfv_cnn_ADVANC_embargo{a.embargo}.csv", index=False)
    T.plot_equity_curves(f"ADVANC CNN (embargo {a.embargo})", dates,
                         {f"{n} (realistic)": m[1]["equity_curve"] for n, m in strat.items()},
                         RESULTS / f"task4_wfv_cnn_ADVANC_embargo{a.embargo}_equity.png")
    pub = pd.read_csv(HERE / "vendor_wfv" / "task4_wfv_trading_results.csv")
    pub = pub[pub["Ticker"] == "ADVANC"]
    print("\n-- ML branch published (ADVANC), realistic return %:")
    for _, r in pub.iterrows():
        print(f"  {r['Strategy']:62s} {r['Total_Return_%_realistic']:7.2f}%  Sharpe {r['Sharpe_realistic']:5.2f}")


if __name__ == "__main__":
    main()
