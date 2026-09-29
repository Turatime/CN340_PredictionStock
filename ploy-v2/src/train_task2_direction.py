"""
Task 2: predict whether TOMORROW's close will be UP or DOWN vs today's
close (binary classification). Per-stock, per-task models -- ADVANC and
KBANK are trained separately.

Fit ONLY on the train split (never train+val, never test) -- val is used
to: (a) select which features to keep, (b) pick each model's
hyperparameters, and (c) compare the 3 algorithms. 3 required algorithms,
1 of them a neural network:
    1. Logistic Regression  (linear baseline, C swept on val)
    2. XGBoost Classifier   (non-linear, tree-based, grid swept on val)
    3. MLP Classifier       (neural network, grid swept on val)

MODELING NOTES
- Class imbalance: both stocks skew "down" (~58-60%) vs "up" (~40-42%) in
  train, so every model uses class balancing (class_weight="balanced" for
  Logistic Regression / MLP's sample weights, scale_pos_weight for
  XGBoost) so none of them can just default to the majority class.
- Feature selection: features are ranked by mutual information with the
  target (train only), then the number kept (8/12/16/20/26) is chosen by
  whichever count scores best on val with a quick probe model. The same
  selected features are then used by all 3 algorithms, so the comparison
  stays fair.

train_and_evaluate(ticker) is reusable by other scripts (e.g. Task 4's
trading-signal layer) that need this task's val predictions/probabilities
without re-running everything from the command line.

Usage:
    python src/train_task2_direction.py
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_utils import get_feature_cols, load_split, prepare_xy
from evaluation import evaluate_classification, format_metrics
from feature_selection import select_features_classification
from tuning import sweep_logistic, sweep_mlp_classifier, sweep_xgb_classifier

TARGET_COL = config.TARGET_UP_DOWN


def prepare_xy_with_dates(df, target_col, feature_cols):
    clean = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    X = clean[feature_cols].values
    y = clean[target_col].values
    return X, y, clean["Date"].values, clean["Close"].values


def train_and_evaluate(ticker: str) -> dict:
    """Fits all 3 algorithms for one ticker on train, evaluates on val.
    Returns a dict with per-model predicted labels + P(up) probabilities,
    plus which model won (highest val F1)."""
    train_df = load_split(ticker, "train")
    val_df = load_split(ticker, "val")
    feature_cols = get_feature_cols(train_df)

    X_train, y_train, dates_train, _ = prepare_xy_with_dates(train_df, TARGET_COL, feature_cols)
    X_val, y_val, dates_val, close_val = prepare_xy_with_dates(val_df, TARGET_COL, feature_cols)

    n_down = (y_train == 0).sum()
    n_up = (y_train == 1).sum()

    selected_names, idx, k, _ = select_features_classification(X_train, y_train, X_val, y_val, feature_cols)
    X_train_sel, X_val_sel = X_train[:, idx], X_val[:, idx]

    models = {}

    best_lr = sweep_logistic(X_train_sel, y_train, X_val_sel, y_val)
    proba_up = best_lr["model"].predict_proba(X_val_sel)[:, 1]
    models["Logistic Regression"] = {
        "metrics": best_lr["metrics"],
        "pred_label": best_lr["model"].predict(X_val_sel),
        "proba_up": proba_up,
        "params": best_lr["params"],
        "model": best_lr["model"],
    }

    best_xgb = sweep_xgb_classifier(X_train_sel, y_train, X_val_sel, y_val, scale_pos_weight=n_down / n_up)
    proba_up = best_xgb["model"].predict_proba(X_val_sel)[:, 1]
    models["XGBoost"] = {
        "metrics": best_xgb["metrics"],
        "pred_label": best_xgb["model"].predict(X_val_sel),
        "proba_up": proba_up,
        "params": best_xgb["params"],
        "model": best_xgb["model"],
    }

    sample_weight = compute_sample_weight("balanced", y_train)
    best_mlp = sweep_mlp_classifier(X_train_sel, y_train, X_val_sel, y_val, sample_weight=sample_weight)
    proba_up = best_mlp["model"].predict_proba(X_val_sel)[:, 1]
    models["MLP"] = {
        "metrics": best_mlp["metrics"],
        "pred_label": best_mlp["model"].predict(X_val_sel),
        "proba_up": proba_up,
        "params": best_mlp["params"],
        "model": best_mlp["model"],
    }

    best_model_name = max(models, key=lambda name: models[name]["metrics"]["F1"])

    # Test-set probabilities from the SAME fitted models (fit on train, every choice
    # made on val). Nothing here is used for selection -- Task 4 reports on it once.
    test_df = load_split(ticker, "test")
    X_test, y_test, dates_test, close_test = prepare_xy_with_dates(test_df, TARGET_COL, feature_cols)
    test = {"dates": dates_test, "close": close_test, "actual_direction": y_test,
            "proba_up": {name: info["model"].predict_proba(X_test[:, idx])[:, 1] for name, info in models.items()}}

    return {
        "test": test,
        "ticker": ticker,
        "dates": dates_val,
        "close_val": close_val,
        "actual_direction": y_val,
        "selected_features": selected_names,
        "feature_cols": feature_cols,
        "feature_idx": idx,
        "n_features": k,
        "models": models,
        "best_model_name": best_model_name,
    }


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for ticker in config.TICKERS:
        result = train_and_evaluate(ticker)
        print(f"\n=== {ticker} -- Task 2 (up/down) ===")
        print(f"val n={len(result['actual_direction'])}, selected {result['n_features']} features: {result['selected_features']}")

        for model_name, info in result["models"].items():
            marker = "  <- best" if model_name == result["best_model_name"] else ""
            print(f"  {model_name:22s} val: {format_metrics(info['metrics'])}  (params: {info['params']}){marker}")
            all_rows.append({"Ticker": ticker, "Model": model_name, **info["metrics"]})

    results_df = pd.DataFrame(all_rows)
    out_path = config.RESULTS_DIR / "task2_direction_val_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
