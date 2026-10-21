"""
3-Fold Rolling Window Walk-Forward Validation (WFV) -- per the team's new
agreement (matches the fold boundaries / embargo used on the
`feature-pruning` branch, so results are directly comparable):

    Fold 1: Train 2021-2023 -> Test 2024
    Fold 2: Train 2022-2024 -> Test 2025
    Fold 3: Train 2023-2025 -> Test 2026

For each fold:
  1. Slice the train window and test window by calendar date.
  2. Drop the last EMBARGO_DAYS rows of the train window (a trading-day
     buffer against the shifted next-day target leaking into the test
     window -- same purpose as the gap in prepare_dataset.py, expressed
     as a fixed day count here to match the team's convention exactly).
  3. INNER split: the (embargoed) train window is split again 80/20 by
     row order into inner-train / inner-val (with its own embargo), used
     ONLY to pick features, hyperparameters, and the winning algorithm.
     The outer test window is never touched during this step.
  4. The winning algorithm/hyperparameters are refit on the FULL
     (embargoed) train window, then scored on the outer test window --
     exactly once. That's the fold's reported result.

Across the 3 folds, this gives ~650 continuous out-of-sample trading days
(2024-2026), the same period the feature-pruning branch reports against.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_utils import get_feature_cols
from evaluation import evaluate_classification, evaluate_regression
from feature_selection import select_features_classification, select_features_regression
from features import build_features
from prepare_dataset import shift_targets_to_next_day
from tuning import sweep_logistic, sweep_mlp_classifier, sweep_mlp_regressor, sweep_xgb_classifier, sweep_xgb_regressor

FOLDS = [
    {"fold": 1, "train_start": "2021-01-01", "train_end": "2023-12-31", "test_start": "2024-01-01", "test_end": "2024-12-31"},
    {"fold": 2, "train_start": "2022-01-01", "train_end": "2024-12-31", "test_start": "2025-01-01", "test_end": "2025-12-31"},
    {"fold": 3, "train_start": "2023-01-01", "train_end": "2025-12-31", "test_start": "2026-01-01", "test_end": "2026-12-31"},
]
EMBARGO_DAYS = 5
INNER_TRAIN_FRACTION = 0.80


def load_full_series(ticker: str, raw=None) -> pd.DataFrame:
    """Features + next-day-shifted targets, computed once on the WHOLE
    series (no split yet) -- each fold slices this same dataframe. Drops
    the ~20-day rolling-window warm-up NaNs at the very start of 2021
    (this only ever affects Fold 1's inner-train)."""
    # raw can be passed in directly (used by the live paper-trading
    # pipeline in src/live/, which fetches fresh data every morning);
    # otherwise the frozen team CSV is read as before.
    if raw is None:
        raw_path = config.RAW_DATA_DIR / config.RAW_FILENAME_TEMPLATE.format(ticker=ticker)
        raw = pd.read_csv(raw_path, parse_dates=["Date"])
    full = build_features(raw)
    full = shift_targets_to_next_day(full)
    feature_cols = get_feature_cols(full)
    full = full.dropna(subset=feature_cols + [config.TARGET_CLOSE_PRICE, config.TARGET_UP_DOWN, config.TARGET_EVEN_ODD]).reset_index(drop=True)
    return full


def slice_fold(full_df: pd.DataFrame, fold_cfg: dict):
    train_start, train_end = pd.Timestamp(fold_cfg["train_start"]), pd.Timestamp(fold_cfg["train_end"])
    test_start, test_end = pd.Timestamp(fold_cfg["test_start"]), pd.Timestamp(fold_cfg["test_end"])

    train_window = full_df[(full_df["Date"] >= train_start) & (full_df["Date"] <= train_end)].reset_index(drop=True)
    test_window = full_df[(full_df["Date"] >= test_start) & (full_df["Date"] <= test_end)].reset_index(drop=True)

    if EMBARGO_DAYS > 0:
        train_window = train_window.iloc[:-EMBARGO_DAYS].reset_index(drop=True)
    return train_window, test_window


def inner_split(train_window: pd.DataFrame):
    n = len(train_window)
    split_idx = int(n * INNER_TRAIN_FRACTION)
    inner_train_end = max(split_idx - EMBARGO_DAYS, 1)
    inner_train = train_window.iloc[:inner_train_end].reset_index(drop=True)
    inner_val = train_window.iloc[split_idx:].reset_index(drop=True)
    return inner_train, inner_val


def _xy_return(df, feature_cols):
    close_today = df["Close"].values
    price_tomorrow = df[config.TARGET_CLOSE_PRICE].values
    y_return = (price_tomorrow - close_today) / close_today
    return df[feature_cols].values, y_return, price_tomorrow, close_today


def _xy_label(df, target_col, feature_cols):
    return df[feature_cols].values, df[target_col].values


# ---------------------------------------------------------------------------
# Task 1: price (regression, predicts % return -> reconstructs price)
# ---------------------------------------------------------------------------

def run_task1_wfv(ticker: str, folds=None, raw=None) -> list[dict]:
    full = load_full_series(ticker, raw)
    feature_cols = get_feature_cols(full)
    results = []

    for fold_cfg in (folds or FOLDS):
        train_window, test_window = slice_fold(full, fold_cfg)
        inner_train, inner_val = inner_split(train_window)

        X_in_tr, y_in_tr, _, _ = _xy_return(inner_train, feature_cols)
        X_in_val, y_in_val, _, _ = _xy_return(inner_val, feature_cols)

        selected_names, idx, k, _ = select_features_regression(X_in_tr, y_in_tr, X_in_val, y_in_val, feature_cols)
        X_in_tr_sel, X_in_val_sel = X_in_tr[:, idx], X_in_val[:, idx]

        candidates = {}
        lr = LinearRegression().fit(X_in_tr_sel, y_in_tr)
        candidates["Linear Regression"] = {
            "mae": evaluate_regression(y_in_val, lr.predict(X_in_val_sel))["MAE"], "params": {}, "inner_model": lr,
        }
        best_xgb = sweep_xgb_regressor(X_in_tr_sel, y_in_tr, X_in_val_sel, y_in_val)
        candidates["XGBoost"] = {"mae": best_xgb["metrics"]["MAE"], "params": best_xgb["params"], "inner_model": best_xgb["model"]}
        best_mlp = sweep_mlp_regressor(X_in_tr_sel, y_in_tr, X_in_val_sel, y_in_val)
        candidates["MLP"] = {"mae": best_mlp["metrics"]["MAE"], "params": best_mlp["params"], "inner_model": best_mlp["model"]}

        winner_name = min(candidates, key=lambda n: candidates[n]["mae"])
        inner_pred_return = candidates[winner_name]["inner_model"].predict(X_in_val_sel)

        X_tr_full, y_tr_full, _, _ = _xy_return(train_window, feature_cols)
        X_te, y_te_ret, price_te, close_te = _xy_return(test_window, feature_cols)
        X_tr_full_sel, X_te_sel = X_tr_full[:, idx], X_te[:, idx]

        if winner_name == "Linear Regression":
            model = LinearRegression()
        elif winner_name == "XGBoost":
            model = XGBRegressor(random_state=config.RANDOM_STATE, **candidates["XGBoost"]["params"])
        else:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("reg", MLPRegressor(
                    max_iter=config.MLP_MAX_ITER, early_stopping=True,
                    random_state=config.RANDOM_STATE, **candidates["MLP"]["params"],
                )),
            ])
        model.fit(X_tr_full_sel, y_tr_full)
        pred_ret = model.predict(X_te_sel)
        pred_price = close_te * (1 + pred_ret)
        metrics = evaluate_regression(price_te, pred_price)

        results.append({
            "fold": fold_cfg["fold"], "test_year": fold_cfg["test_start"][:4],
            "winner": winner_name, "n_features": k, "n_test": len(test_window),
            **metrics,
            "_dates": test_window["Date"].values,
            "_pred_return": pred_ret,
            "_actual_return": y_te_ret,
            "_close_today": close_te,
            "_actual_price": price_te,
            "_inner_pred_return": inner_pred_return,
            "_inner_actual_return": y_in_val,
            "_model": model, "_feature_idx": idx, "_feature_cols": feature_cols,
        })
    return results


# ---------------------------------------------------------------------------
# Task 2: direction (classification, class-balanced)
# ---------------------------------------------------------------------------

def run_task2_wfv(ticker: str, folds=None, raw=None) -> list[dict]:
    full = load_full_series(ticker, raw)
    feature_cols = get_feature_cols(full)
    results = []

    for fold_cfg in (folds or FOLDS):
        train_window, test_window = slice_fold(full, fold_cfg)
        inner_train, inner_val = inner_split(train_window)

        X_in_tr, y_in_tr = _xy_label(inner_train, config.TARGET_UP_DOWN, feature_cols)
        X_in_val, y_in_val = _xy_label(inner_val, config.TARGET_UP_DOWN, feature_cols)
        _, y_in_val_ret, _, _ = _xy_return(inner_val, feature_cols)
        n_down, n_up = (y_in_tr == 0).sum(), (y_in_tr == 1).sum()

        selected_names, idx, k, _ = select_features_classification(X_in_tr, y_in_tr, X_in_val, y_in_val, feature_cols)
        X_in_tr_sel, X_in_val_sel = X_in_tr[:, idx], X_in_val[:, idx]

        candidates = {}
        best_lr = sweep_logistic(X_in_tr_sel, y_in_tr, X_in_val_sel, y_in_val)
        candidates["Logistic Regression"] = {"f1": best_lr["metrics"]["F1"], "params": best_lr["params"], "inner_model": best_lr["model"]}
        best_xgb = sweep_xgb_classifier(X_in_tr_sel, y_in_tr, X_in_val_sel, y_in_val, scale_pos_weight=n_down / max(n_up, 1))
        candidates["XGBoost"] = {"f1": best_xgb["metrics"]["F1"], "params": best_xgb["params"], "inner_model": best_xgb["model"]}
        sw = compute_sample_weight("balanced", y_in_tr)
        best_mlp = sweep_mlp_classifier(X_in_tr_sel, y_in_tr, X_in_val_sel, y_in_val, sample_weight=sw)
        candidates["MLP"] = {"f1": best_mlp["metrics"]["F1"], "params": best_mlp["params"], "inner_model": best_mlp["model"]}

        winner_name = max(candidates, key=lambda n: candidates[n]["f1"])

        # --- Decision-threshold tuning (raises F1 beyond the default 0.5
        # cutoff): sweep the classification threshold on the WINNER's
        # inner-val probabilities only, picking whichever threshold gives
        # the best F1 there. This is still tuned on inner-val, never on
        # the outer blind test -- same discipline as feature/hyperparameter
        # selection above.
        inner_proba_val = candidates[winner_name]["inner_model"].predict_proba(X_in_val_sel)[:, 1]
        threshold_grid = np.arange(0.30, 0.71, 0.025)
        best_threshold, best_thr_f1 = 0.5, -1.0
        for thr in threshold_grid:
            thr_pred = (inner_proba_val >= thr).astype(int)
            thr_f1 = evaluate_classification(y_in_val, thr_pred)["F1"]
            if thr_f1 > best_thr_f1:
                best_threshold, best_thr_f1 = float(thr), thr_f1

        X_tr_full, y_tr_full = _xy_label(train_window, config.TARGET_UP_DOWN, feature_cols)
        X_te, y_te = _xy_label(test_window, config.TARGET_UP_DOWN, feature_cols)
        X_tr_full_sel, X_te_sel = X_tr_full[:, idx], X_te[:, idx]
        n_down_full, n_up_full = (y_tr_full == 0).sum(), (y_tr_full == 1).sum()

        if winner_name == "Logistic Regression":
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=config.RANDOM_STATE, **candidates["Logistic Regression"]["params"],
                )),
            ])
            model.fit(X_tr_full_sel, y_tr_full)
        elif winner_name == "XGBoost":
            model = XGBClassifier(
                random_state=config.RANDOM_STATE, eval_metric="logloss",
                scale_pos_weight=n_down_full / max(n_up_full, 1), **candidates["XGBoost"]["params"],
            )
            model.fit(X_tr_full_sel, y_tr_full)
        else:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(
                    max_iter=config.MLP_MAX_ITER, early_stopping=True,
                    random_state=config.RANDOM_STATE, **candidates["MLP"]["params"],
                )),
            ])
            sw_full = compute_sample_weight("balanced", y_tr_full)
            model.fit(X_tr_full_sel, y_tr_full, clf__sample_weight=sw_full)

        proba_up = model.predict_proba(X_te_sel)[:, 1]
        y_pred = (proba_up >= best_threshold).astype(int)  # tuned threshold, not the default 0.5
        metrics = evaluate_classification(y_te, y_pred)

        results.append({
            "fold": fold_cfg["fold"], "test_year": fold_cfg["test_start"][:4],
            "winner": winner_name, "n_features": k, "n_test": len(test_window),
            "threshold": best_threshold,
            **metrics,
            "_dates": test_window["Date"].values,
            "_proba_up": proba_up,
            "_inner_proba_up": inner_proba_val,
            "_inner_actual_return": y_in_val_ret,
            "_model": model, "_feature_idx": idx, "_feature_cols": feature_cols,
        })
    return results


# ---------------------------------------------------------------------------
# Task 3: odd/even (classification, no class balancing -- near-balanced)
# ---------------------------------------------------------------------------

def run_task3_wfv(ticker: str, folds=None, raw=None) -> list[dict]:
    full = load_full_series(ticker, raw)
    feature_cols = get_feature_cols(full)
    results = []

    for fold_cfg in (folds or FOLDS):
        train_window, test_window = slice_fold(full, fold_cfg)
        inner_train, inner_val = inner_split(train_window)

        X_in_tr, y_in_tr = _xy_label(inner_train, config.TARGET_EVEN_ODD, feature_cols)
        X_in_val, y_in_val = _xy_label(inner_val, config.TARGET_EVEN_ODD, feature_cols)

        selected_names, idx, k, _ = select_features_classification(X_in_tr, y_in_tr, X_in_val, y_in_val, feature_cols)
        X_in_tr_sel, X_in_val_sel = X_in_tr[:, idx], X_in_val[:, idx]

        candidates = {}
        best_lr = sweep_logistic(X_in_tr_sel, y_in_tr, X_in_val_sel, y_in_val, class_weight=None)
        candidates["Logistic Regression"] = {"f1": best_lr["metrics"]["F1"], "params": best_lr["params"], "inner_model": best_lr["model"]}
        best_xgb = sweep_xgb_classifier(X_in_tr_sel, y_in_tr, X_in_val_sel, y_in_val)
        candidates["XGBoost"] = {"f1": best_xgb["metrics"]["F1"], "params": best_xgb["params"], "inner_model": best_xgb["model"]}
        best_mlp = sweep_mlp_classifier(X_in_tr_sel, y_in_tr, X_in_val_sel, y_in_val)
        candidates["MLP"] = {"f1": best_mlp["metrics"]["F1"], "params": best_mlp["params"], "inner_model": best_mlp["model"]}

        winner_name = max(candidates, key=lambda n: candidates[n]["f1"])

        # Same decision-threshold tuning as Task 2 (src/wfv.py::run_task2_wfv):
        # sweep the cutoff on the WINNER's own inner-val probabilities only,
        # pick whichever threshold maximizes F1 there, then apply that fixed
        # threshold to the blind outer test fold. Odd/even labels are close
        # to balanced already, so the gain here is expected to be smaller
        # than Task 2's, but the discipline (tune only on inner-val) is the
        # same and it keeps the pipeline consistent across both tasks.
        inner_proba_val = candidates[winner_name]["inner_model"].predict_proba(X_in_val_sel)[:, 1]
        threshold_grid = np.arange(0.30, 0.71, 0.025)
        best_threshold, best_thr_f1 = 0.5, -1.0
        for thr in threshold_grid:
            thr_pred = (inner_proba_val >= thr).astype(int)
            thr_f1 = evaluate_classification(y_in_val, thr_pred)["F1"]
            if thr_f1 > best_thr_f1:
                best_threshold, best_thr_f1 = float(thr), thr_f1

        X_tr_full, y_tr_full = _xy_label(train_window, config.TARGET_EVEN_ODD, feature_cols)
        X_te, y_te = _xy_label(test_window, config.TARGET_EVEN_ODD, feature_cols)
        X_tr_full_sel, X_te_sel = X_tr_full[:, idx], X_te[:, idx]

        if winner_name == "Logistic Regression":
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(
                    max_iter=1000, random_state=config.RANDOM_STATE, **candidates["Logistic Regression"]["params"],
                )),
            ])
        elif winner_name == "XGBoost":
            model = XGBClassifier(random_state=config.RANDOM_STATE, eval_metric="logloss", **candidates["XGBoost"]["params"])
        else:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(
                    max_iter=config.MLP_MAX_ITER, early_stopping=True,
                    random_state=config.RANDOM_STATE, **candidates["MLP"]["params"],
                )),
            ])
        model.fit(X_tr_full_sel, y_tr_full)
        proba_1 = model.predict_proba(X_te_sel)[:, 1]
        y_pred = (proba_1 >= best_threshold).astype(int)  # tuned threshold, not the default 0.5
        metrics = evaluate_classification(y_te, y_pred)

        results.append({
            "fold": fold_cfg["fold"], "test_year": fold_cfg["test_start"][:4],
            "winner": winner_name, "n_features": k, "n_test": len(test_window),
            "threshold": best_threshold,
            **metrics,
            "_model": model, "_feature_idx": idx, "_feature_cols": feature_cols,
        })
    return results


def summarize(fold_results: list[dict], metric_keys: list[str]) -> dict:
    """Mean +/- Std across folds for the given metric keys, matching the
    team's report format."""
    out = {}
    for key in metric_keys:
        values = np.array([r[key] for r in fold_results], dtype=float)
        out[key] = {"mean": values.mean(), "std": values.std(ddof=0)}
    return out
