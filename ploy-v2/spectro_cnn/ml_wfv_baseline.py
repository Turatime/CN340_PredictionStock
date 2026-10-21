"""
Team ML walk-forward (vendor_wfv/wfv_team.py, unchanged) re-run for ADVANC + naive per-fold baselines.
Purpose: (1) check this environment reproduces the team's published per-fold numbers,
(2) give the CNN an apples-to-apples reference under the same folds.
Usage: python spectro_cnn/ml_wfv_baseline.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "src", HERE / "vendor_wfv"):
    sys.path.insert(0, str(p))
import config  # noqa: E402
import wfv_team as W  # noqa: E402
from evaluation import evaluate_classification, evaluate_regression  # noqa: E402

TICKER = "ADVANC"


def naive_rows(full):
    rows = []
    for f in W.FOLDS:
        tr, te = W.slice_fold(full, f)
        close, nxt = te["Close"].values, te[config.TARGET_CLOSE_PRICE].values
        r = evaluate_regression(nxt, close)
        rows.append({"Task": "T1 price", "Model": "No-change baseline", "fold": f["fold"], **r})
        up = te[config.TARGET_UP_DOWN].values.astype(int)
        rows.append({"Task": "T2 direction", "Model": "Always-up baseline", "fold": f["fold"], **evaluate_classification(up, np.ones_like(up))})
        eo = te[config.TARGET_EVEN_ODD].values.astype(int)
        maj = int(round(tr[config.TARGET_EVEN_ODD].mean()))
        rows.append({"Task": "T3 even/odd", "Model": f"Train-majority baseline", "fold": f["fold"], **evaluate_classification(eo, np.full_like(eo, maj))})
    return rows


def main():
    full = W.load_full_series(TICKER)
    rows = naive_rows(full)
    for name, fn in (("T1 price", W.run_task1_wfv), ("T2 direction", W.run_task2_wfv), ("T3 even/odd", W.run_task3_wfv)):
        for r in fn(TICKER):
            keep = {k: v for k, v in r.items() if not k.startswith("_")}
            rows.append({"Task": name, "Model": f"ML WFV winner ({r['winner']})", **keep})
    out = pd.DataFrame(rows).drop(columns=["winner"], errors="ignore")
    path = HERE / "results" / f"ml_wfv_{TICKER}_reproduced.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))
    pub = pd.read_csv(HERE / "vendor_wfv" / "wfv_per_fold_results.csv")
    pub = pub[pub["Ticker"] == TICKER]
    print("\n== reproduction check vs team's published wfv_per_fold_results.csv (ADVANC)")
    for task, key in (("Task 1 (price)", "MAE"), ("Task 2 (direction)", "F1"), ("Task 3 (odd/even)", "F1")):
        mine_task = {"Task 1 (price)": "T1 price", "Task 2 (direction)": "T2 direction", "Task 3 (odd/even)": "T3 even/odd"}[task]
        m = out[(out["Task"] == mine_task) & out["Model"].str.startswith("ML WFV")].set_index("fold")[key]
        p = pub[pub["Task"] == task].set_index("fold")[key]
        print(f"{task:20s} {key}: mine={m.round(3).to_dict()} | published={p.round(3).to_dict()}")


if __name__ == "__main__":
    main()
