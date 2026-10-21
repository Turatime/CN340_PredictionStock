"""
ML-branch baselines on BOTH val and test, for a like-for-like comparison with the CNN.

The ML scripts only publish val metrics (results/*_val_results.csv). This re-runs their
own functions (unchanged) and scores the already-fitted models on test as well. Nothing
is re-selected on test: every choice is the val-based one the ML scripts make.

Also checks that val numbers reproduce results/*_val_results.csv (library versions can
shift MLP / XGBoost slightly).

Usage:  python spectro_cnn/ml_baseline_test.py [--ticker ADVANC]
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
import config  # noqa: E402
from data_utils import get_feature_cols, load_split, prepare_xy  # noqa: E402
from evaluation import evaluate_classification, evaluate_regression  # noqa: E402
from feature_selection import select_features_classification  # noqa: E402
from train_task1_price import train_and_evaluate as task1  # noqa: E402
from train_task2_direction import prepare_xy_with_dates, train_and_evaluate as task2  # noqa: E402
from tuning import sweep_logistic, sweep_mlp_classifier, sweep_xgb_classifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="ADVANC")
    t = ap.parse_args().ticker
    rows = []

    # ---- Task 1 ----
    r1 = task1(t)
    for name, info in r1["models"].items():
        rows.append({"Task": "T1 price", "Model": name, "Split": "val", **info["metrics"]})
        pt = r1["test"]["close"] * (1 + r1["test"]["pred_return"][name])
        rows.append({"Task": "T1 price", "Model": name, "Split": "test", **evaluate_regression(r1["test"]["actual_price"], pt)})
    rows.append({"Task": "T1 price", "Model": "No-change baseline", "Split": "val",
                 **evaluate_regression(r1["actual_price"], r1["close_val"])})
    rows.append({"Task": "T1 price", "Model": "No-change baseline", "Split": "test",
                 **evaluate_regression(r1["test"]["actual_price"], r1["test"]["close"])})

    # ---- Task 2 ----
    r2 = task2(t)
    test_df = load_split(t, "test")
    y_test = prepare_xy_with_dates(test_df, config.TARGET_UP_DOWN, r2["feature_cols"])[1].astype(int)
    for name, info in r2["models"].items():
        rows.append({"Task": "T2 direction", "Model": name, "Split": "val", **info["metrics"]})
        rows.append({"Task": "T2 direction", "Model": name, "Split": "test",
                     **evaluate_classification(y_test, (r2["test"]["proba_up"][name] >= 0.5).astype(int))})
    rows.append({"Task": "T2 direction", "Model": "Always-up baseline", "Split": "val",
                 **evaluate_classification(r2["actual_direction"].astype(int), np.ones(len(r2["actual_direction"]), int))})
    rows.append({"Task": "T2 direction", "Model": "Always-up baseline", "Split": "test",
                 **evaluate_classification(y_test, np.ones_like(y_test))})

    # ---- Task 3 (mirrors src/train_task3_evenodd.py, plus test scoring) ----
    tr, va = load_split(t, "train"), load_split(t, "val")
    cols = get_feature_cols(tr)
    Xtr, ytr, _ = prepare_xy(tr, config.TARGET_EVEN_ODD, cols)
    Xva, yva, _ = prepare_xy(va, config.TARGET_EVEN_ODD, cols)
    Xte, yte, _ = prepare_xy(test_df, config.TARGET_EVEN_ODD, cols)
    _, idx, _, _ = select_features_classification(Xtr, ytr, Xva, yva, cols)
    fits = {
        "Logistic Regression": sweep_logistic(Xtr[:, idx], ytr, Xva[:, idx], yva, class_weight=None),
        "XGBoost": sweep_xgb_classifier(Xtr[:, idx], ytr, Xva[:, idx], yva),
        "MLP": sweep_mlp_classifier(Xtr[:, idx], ytr, Xva[:, idx], yva),
    }
    for name, b in fits.items():
        rows.append({"Task": "T3 even/odd", "Model": name, "Split": "val", **b["metrics"]})
        rows.append({"Task": "T3 even/odd", "Model": name, "Split": "test",
                     **evaluate_classification(yte.astype(int), b["model"].predict(Xte[:, idx]).astype(int))})
    maj = int(round(ytr.mean()))
    rows.append({"Task": "T3 even/odd", "Model": f"Train-majority baseline (always {maj})", "Split": "val",
                 **evaluate_classification(yva.astype(int), np.full(len(yva), maj))})
    rows.append({"Task": "T3 even/odd", "Model": f"Train-majority baseline (always {maj})", "Split": "test",
                 **evaluate_classification(yte.astype(int), np.full(len(yte), maj))})

    out = pd.DataFrame(rows)
    out.insert(0, "Ticker", t)
    path = HERE / "results" / f"ml_baseline_{t}_val_test.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))

    # reproducibility check against the team's published val CSVs
    for fname, task in (("task1_price_val_results.csv", "T1 price"), ("task2_direction_val_results.csv", "T2 direction"),
                        ("task3_evenodd_val_results.csv", "T3 even/odd")):
        pub = pd.read_csv(config.RESULTS_DIR / fname)
        pub = pub[pub["Ticker"] == t].set_index("Model")
        mine = out[(out["Task"] == task) & (out["Split"] == "val")].set_index("Model")
        metric = "MAE" if task == "T1 price" else "F1"
        diffs = {m: round(float(mine.loc[m, metric] - pub.loc[m, metric]), 4) for m in pub.index if m in mine.index}
        print(f"reproduce {fname}: {metric} mine-minus-published = {diffs}")


if __name__ == "__main__":
    main()
