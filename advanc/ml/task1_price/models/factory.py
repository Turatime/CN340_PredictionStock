"""The four ML models for Task 1 and their tuning grids.

Model choice comes from `origin/main:task1_price/models/model_factory.py`
(ANN, XGBoost, CatBoost, RandomForest, SVM, Ridge). We keep ANN, RandomForest
and Ridge, and use HistGradientBoosting in place of XGBoost/CatBoost because the
project plan pins scikit-learn only (results changed between xgboost versions,
see docs/superpowers/plans/2026-10-27-intraday-1m.md, Design table row 6).

Ridge and ANN get a StandardScaler inside the pipeline, so the scaler is fitted
on the training rows only. Trees split on thresholds and do not need scaling.
Why each grid value was chosen is written in `tuning/README.md`.
"""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from advanc.ml.task1_price.config import RANDOM_STATE

MODEL_NAMES = ["Ridge", "RandomForest", "HistGB", "ANN"]
SCALED = {"Ridge", "ANN"}

# Defaults before tuning (also the values used when a grid is skipped with --fast).
DEFAULTS = {
    "Ridge": {"alpha": 1.0},
    "RandomForest": {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 50, "max_features": 0.5},
    "HistGB": {"max_iter": 200, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 50,
               "l2_regularization": 1.0},
    "ANN": {"hidden_layer_sizes": (32, 16), "alpha": 1.0, "learning_rate_init": 1e-3},
}

GRIDS = {
    "Ridge": {"alpha": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]},
    "RandomForest": {"max_depth": [3, 5, 8], "min_samples_leaf": [20, 50, 100, 200],
                     "max_features": ["sqrt", 0.5, 1.0]},
    "HistGB": {"learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3, 5],
               "min_samples_leaf": [20, 50, 100], "l2_regularization": [0.0, 1.0]},
    "ANN": {"hidden_layer_sizes": [(16,), (32, 16), (64, 32)], "alpha": [0.01, 0.1, 1.0, 10.0]},
}

FAST_GRIDS = {
    "Ridge": {"alpha": [1.0, 100.0]},
    "RandomForest": {"min_samples_leaf": [50, 200]},
    "HistGB": {"max_depth": [2, 3]},
    "ANN": {"alpha": [1.0, 10.0]},
}


def make_model(name: str, params: dict | None = None):
    p = dict(DEFAULTS[name])
    p.update(params or {})
    if name == "Ridge":
        est = Ridge(alpha=p["alpha"])
    elif name == "RandomForest":
        est = RandomForestRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                    min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                    n_jobs=-1, random_state=RANDOM_STATE)
    elif name == "HistGB":
        est = HistGradientBoostingRegressor(max_iter=p["max_iter"], learning_rate=p["learning_rate"],
                                            max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                            l2_regularization=p["l2_regularization"], early_stopping=False,
                                            random_state=RANDOM_STATE)
    elif name == "ANN":
        est = MLPRegressor(hidden_layer_sizes=p["hidden_layer_sizes"], alpha=p["alpha"],
                           learning_rate_init=p["learning_rate_init"], max_iter=1000,
                           early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                           random_state=RANDOM_STATE)
    else:
        raise ValueError(name)
    if name in SCALED:
        return Pipeline([("scale", StandardScaler()), ("model", est)])
    return est


def selector_model():
    """Small, fast model used to score feature subsets in forward/backward selection."""
    return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_depth=3,
                                         min_samples_leaf=50, l2_regularization=1.0,
                                         early_stopping=False, random_state=RANDOM_STATE)
