"""
Task 1: predict TOMORROW's closing price (regression). Per-stock, per-task
models -- ADVANC and KBANK are trained separately.

Fit ONLY on the train split (never train+val, never test) -- val is used
to: (a) select which features to keep, (b) pick each model's
hyperparameters, and (c) compare the 3 algorithms. 3 required algorithms,
1 of them a neural network:
    1. Linear Regression     (linear baseline)
    2. XGBoost Regressor     (non-linear, tree-based, grid swept on val)
    3. MLP Regressor         (neural network, grid swept on val)

MODELING NOTE -- predict the RETURN, not the raw price level.
Both ADVANC and KBANK trend upward over 2021-2026, so a naive model that
learns "closing price" directly ends up extrapolating beyond the price
range it saw in train once it reaches 2025-2026 val/test data. Tree
models (XGBoost) cannot extrapolate past the max leaf value they were
trained on at all -- this is why an earlier version of this script gave
XGBoost a negative R2 on val. Instead, every model here predicts
tomorrow's % return vs today's close:
    y = (tomorrow's close - today's close) / today's close
and predictions are converted back to a price with
    predicted_price = today's close * (1 + predicted_return)
before scoring. Feature selection (mutual information ranked on train,
count swept on val) is done on the return target too, so it's picking
features that predict the movement, not just the price level.

train_and_evaluate(ticker) is reusable by other scripts (e.g. Task 4's
trading-signal layer) that need this task's val predictions without
re-running everything from the command line.

Usage:
    python src/train_task1_price.py
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_utils import get_feature_cols, load_split
from evaluation import evaluate_regression, format_metrics
from feature_selection import select_features_regression
from tuning import sweep_mlp_regressor, sweep_xgb_regressor

TARGET_COL = config.TARGET_CLOSE_PRICE


def prepare_xy_return(df: pd.DataFrame, feature_cols: list[str]):
    """Like data_utils.prepare_xy, but also returns today's Close (needed
    to convert the return target back into a price) and computes the
    return target itself."""
    clean = df.dropna(subset=feature_cols + [TARGET_COL]).reset_index(drop=True)
    X = clean[feature_cols].values
    close_today = clean["Close"].values
    price_tomorrow = clean[TARGET_COL].values
    y_return = (price_tomorrow - close_today) / close_today
    return X, y_return, price_tomorrow, close_today, clean["Date"].values


def train_and_evaluate(ticker: str) -> dict:
    """Fits all 3 algorithms for one ticker on train, evaluates on val.
    Returns a dict with per-model predictions/metrics plus which model won
    (lowest val MAE), so callers can reuse the val predictions directly."""
    train_df = load_split(ticker, "train")
    val_df = load_split(ticker, "val")
    feature_cols = get_feature_cols(train_df)

    X_train, y_train_ret, _, _, _ = prepare_xy_return(train_df, feature_cols)
    X_val, y_val_ret, price_val, close_val, dates_val = prepare_xy_return(val_df, feature_cols)

    selected_names, idx, k, _ = select_features_regression(X_train, y_train_ret, X_val, y_val_ret, feature_cols)
    X_train_sel, X_val_sel = X_train[:, idx], X_val[:, idx]

    models = {}

    lr = LinearRegression()
    lr.fit(X_train_sel, y_train_ret)
    pred_ret = lr.predict(X_val_sel)
    pred_price = close_val * (1 + pred_ret)
    models["Linear Regression"] = {
        "metrics": evaluate_regression(price_val, pred_price),
        "pred_price": pred_price,
        "pred_return": pred_ret,
        "params": {},
        "model": lr,
    }

    best_xgb = sweep_xgb_regressor(X_train_sel, y_train_ret, X_val_sel, y_val_ret)
    pred_ret = best_xgb["model"].predict(X_val_sel)
    pred_price = close_val * (1 + pred_ret)
    models["XGBoost"] = {
        "metrics": evaluate_regression(price_val, pred_price),
        "pred_price": pred_price,
        "pred_return": pred_ret,
        "params": best_xgb["params"],
        "model": best_xgb["model"],
    }

    best_mlp = sweep_mlp_regressor(X_train_sel, y_train_ret, X_val_sel, y_val_ret)
    pred_ret = best_mlp["model"].predict(X_val_sel)
    pred_price = close_val * (1 + pred_ret)
    models["MLP"] = {
        "metrics": evaluate_regression(price_val, pred_price),
        "pred_price": pred_price,
        "pred_return": pred_ret,
        "params": best_mlp["params"],
        "model": best_mlp["model"],
    }

    best_model_name = min(models, key=lambda name: models[name]["metrics"]["MAE"])

    # Test-set predictions from the SAME fitted models (fit on train, every choice
    # made on val). Nothing here is used for selection -- Task 4 reports on it once.
    test_df = load_split(ticker, "test")
    X_test, _, price_test, close_test, dates_test = prepare_xy_return(test_df, feature_cols)
    test = {"dates": dates_test, "close": close_test, "actual_price": price_test,
            "pred_return": {name: info["model"].predict(X_test[:, idx]) for name, info in models.items()}}

    return {
        "test": test,
        "ticker": ticker,
        "dates": dates_val,
        "close_val": close_val,
        "actual_price": price_val,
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
        print(f"\n=== {ticker} -- Task 1 (closing price, predicting % return) ===")
        print(f"val n={len(result['actual_price'])}, selected {result['n_features']} features: {result['selected_features']}")

        for model_name, info in result["models"].items():
            marker = "  <- best" if model_name == result["best_model_name"] else ""
            print(f"  {model_name:22s} val: {format_metrics(info['metrics'])}  (params: {info['params']}){marker}")
            all_rows.append({"Ticker": ticker, "Model": model_name, **info["metrics"]})

    results_df = pd.DataFrame(all_rows)
    out_path = config.RESULTS_DIR / "task1_price_val_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
