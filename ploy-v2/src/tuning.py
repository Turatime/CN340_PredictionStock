"""
Small hyperparameter sweeps for the MLP (neural network) models, scored on
the VALIDATION set only (never test). This is standard practice -- val
exists precisely so hyperparameters can be chosen this way -- as long as
test is never looked at until every model, including these choices, is
fully fixed.
"""

import sys
from pathlib import Path

from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from evaluation import evaluate_classification, evaluate_regression

# Small, deliberately cheap grid -- this is a beginner-scale dataset
# (<1000 train rows), a bigger grid mainly risks overfitting val, not
# finding real gains.
MLP_GRID = [
    {"hidden_layer_sizes": hidden, "alpha": alpha}
    for hidden in [(16,), (32, 16), (64, 32)]
    for alpha in [0.001, 0.01, 0.1]
]


def sweep_mlp_classifier(X_train, y_train, X_val, y_val, sample_weight=None):
    """Tries every combo in MLP_GRID, scores by F1 on val, returns the best
    fitted pipeline + its params + its val metrics."""
    best = None
    for params in MLP_GRID:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                max_iter=config.MLP_MAX_ITER,
                early_stopping=True,
                random_state=config.RANDOM_STATE,
                **params,
            )),
        ])
        fit_kwargs = {"clf__sample_weight": sample_weight} if sample_weight is not None else {}
        pipe.fit(X_train, y_train, **fit_kwargs)
        y_pred = pipe.predict(X_val)
        metrics = evaluate_classification(y_val, y_pred)
        if best is None or metrics["F1"] > best["metrics"]["F1"]:
            best = {"model": pipe, "params": params, "metrics": metrics}
    return best


def sweep_mlp_regressor(X_train, y_train, X_val, y_val):
    """Tries every combo in MLP_GRID, scores by MAE (lower is better) on
    val, returns the best fitted pipeline + its params + its val metrics."""
    best = None
    for params in MLP_GRID:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reg", MLPRegressor(
                max_iter=config.MLP_MAX_ITER,
                early_stopping=True,
                random_state=config.RANDOM_STATE,
                **params,
            )),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_val)
        metrics = evaluate_regression(y_val, y_pred)
        if best is None or metrics["MAE"] < best["metrics"]["MAE"]:
            best = {"model": pipe, "params": params, "metrics": metrics}
    return best


# ---------------------------------------------------------------------------
# XGBoost sweeps (same idea: small grid, scored on val only)
# ---------------------------------------------------------------------------

from xgboost import XGBClassifier, XGBRegressor

XGB_GRID = [
    {"n_estimators": n, "max_depth": d, "learning_rate": lr}
    for n in [100, 200, 300]
    for d in [2, 3, 4]
    for lr in [0.03, 0.05, 0.1]
]


def sweep_xgb_classifier(X_train, y_train, X_val, y_val, scale_pos_weight=None):
    best = None
    for params in XGB_GRID:
        model = XGBClassifier(
            random_state=config.RANDOM_STATE,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight if scale_pos_weight is not None else 1.0,
            **params,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        metrics = evaluate_classification(y_val, y_pred)
        if best is None or metrics["F1"] > best["metrics"]["F1"]:
            best = {"model": model, "params": params, "metrics": metrics}
    return best


def sweep_xgb_regressor(X_train, y_train, X_val, y_val):
    best = None
    for params in XGB_GRID:
        model = XGBRegressor(random_state=config.RANDOM_STATE, **params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        metrics = evaluate_regression(y_val, y_pred)
        if best is None or metrics["MAE"] < best["metrics"]["MAE"]:
            best = {"model": model, "params": params, "metrics": metrics}
    return best


# ---------------------------------------------------------------------------
# Logistic Regression sweep (regularization strength C)
# ---------------------------------------------------------------------------

from sklearn.linear_model import LogisticRegression

LOGREG_C_GRID = [0.01, 0.1, 1.0, 10.0]


def sweep_logistic(X_train, y_train, X_val, y_val, class_weight="balanced"):
    best = None
    for C in LOGREG_C_GRID:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=C, max_iter=1000, class_weight=class_weight, random_state=config.RANDOM_STATE
            )),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_val)
        metrics = evaluate_classification(y_val, y_pred)
        if best is None or metrics["F1"] > best["metrics"]["F1"]:
            best = {"model": pipe, "params": {"C": C}, "metrics": metrics}
    return best
