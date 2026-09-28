"""
Task 3: predict whether TOMORROW's closing price will have an odd or even
last digit (binary classification). Per-stock, per-task models -- ADVANC
and KBANK are trained separately.

Fit ONLY on the train split (never train+val, never test) -- val is used
to: (a) select which features to keep, (b) pick each model's
hyperparameters, and (c) compare the 3 algorithms. 3 required algorithms,
1 of them a neural network:
    1. Logistic Regression  (linear baseline, C swept on val)
    2. XGBoost Classifier   (non-linear, tree-based, grid swept on val)
    3. MLP Classifier       (neural network, grid swept on val)

Train labels are close to balanced already (47-53% either way, unlike
Task 2), so class-weighting is not applied here.

Usage:
    python src/train_task3_evenodd.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_utils import get_feature_cols, load_split, prepare_xy
from evaluation import format_metrics
from feature_selection import select_features_classification
from tuning import sweep_logistic, sweep_mlp_classifier, sweep_xgb_classifier

TARGET_COL = config.TARGET_EVEN_ODD


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for ticker in config.TICKERS:
        train_df = load_split(ticker, "train")
        val_df = load_split(ticker, "val")
        feature_cols = get_feature_cols(train_df)

        X_train, y_train, _ = prepare_xy(train_df, TARGET_COL, feature_cols)
        X_val, y_val, _ = prepare_xy(val_df, TARGET_COL, feature_cols)

        print(f"\n=== {ticker} -- Task 3 (odd/even) ===")
        print(f"train n={len(y_train)}, val n={len(y_val)}, features={len(feature_cols)}")
        print(f"train label balance: even={(y_train == 0).mean() * 100:.1f}%, odd={(y_train == 1).mean() * 100:.1f}%")

        selected_names, idx, k, _ = select_features_classification(
            X_train, y_train, X_val, y_val, feature_cols
        )
        print(f"selected {k}/{len(feature_cols)} features: {selected_names}")
        X_train_sel, X_val_sel = X_train[:, idx], X_val[:, idx]

        # --- Logistic Regression (C swept, no class-weighting -- labels are
        # already close to balanced for this task) -----------------------------
        best_lr = sweep_logistic(X_train_sel, y_train, X_val_sel, y_val, class_weight=None)
        metrics = best_lr["metrics"]
        print(f"  {'Logistic Regression':22s} val: {format_metrics(metrics)}  (best C={best_lr['params']['C']})")
        all_rows.append({"Ticker": ticker, "Model": "Logistic Regression", **metrics})

        # --- XGBoost (grid swept on val) --------------------------------------
        best_xgb = sweep_xgb_classifier(X_train_sel, y_train, X_val_sel, y_val)
        metrics = best_xgb["metrics"]
        print(f"  {'XGBoost':22s} val: {format_metrics(metrics)}  (best params: {best_xgb['params']})")
        all_rows.append({"Ticker": ticker, "Model": "XGBoost", **metrics})

        # --- MLP (grid swept on val) --------------------------------------------
        best_mlp = sweep_mlp_classifier(X_train_sel, y_train, X_val_sel, y_val)
        metrics = best_mlp["metrics"]
        print(f"  {'MLP':22s} val: {format_metrics(metrics)}  (best params: {best_mlp['params']})")
        all_rows.append({"Ticker": ticker, "Model": "MLP", **metrics})

    results_df = pd.DataFrame(all_rows)
    out_path = config.RESULTS_DIR / "task3_evenodd_val_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
