"""Grid search over the day-blocked folds inside the train days.

Scoring is mean price RMSE in baht across folds. The val days are not used here;
they are only used afterwards to pick the best model, and the test days once at
the end.

The chosen setting follows the one-standard-error rule (Hastie, Tibshirani,
Friedman 2009, ESL section 7.10; Breiman et al. 1984 for CART): among all
settings whose CV RMSE is within one standard error of the lowest, take the
simplest one. With 3 folds on a few days the lowest CV score is noisy, and the
plain minimum kept picking the most flexible models, which overfit on 1m data.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from advanc.ml.task1_price.evaluation.metrics import rmse, to_price
from advanc.ml.task1_price.models.factory import DEFAULTS, make_model


# How to rank settings from simplest to most complex (smaller key = simpler).
def _simplicity_key(name: str, p: dict) -> tuple:
    if name == "Ridge":
        return (-p["alpha"],)
    if name == "RandomForest":
        return (-p["min_samples_leaf"], p["max_depth"], 0 if p["max_features"] == "sqrt" else float(p["max_features"]))
    if name == "HistGB":
        return (p["max_depth"], -p["min_samples_leaf"], -p["l2_regularization"], p["learning_rate"])
    if name == "ANN":
        return (-p["alpha"], sum(p["hidden_layer_sizes"]))
    return ()


def _combos(grid: dict):
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def grid_search(name: str, frame: pd.DataFrame, feats: list, folds, grid: dict, log=print):
    X = frame[feats].values
    y = frame["y_ret_bps"].values
    close, y_price = frame["close"].values, frame["y_price"].values
    rows = []
    for params in _combos(grid):
        fold_scores, train_scores = [], []
        for fit_idx, val_idx in folds:
            m = make_model(name, params)
            m.fit(X[fit_idx], y[fit_idx])
            fold_scores.append(rmse(y_price[val_idx], to_price(close[val_idx], m.predict(X[val_idx]))))
            train_scores.append(rmse(y_price[fit_idx], to_price(close[fit_idx], m.predict(X[fit_idx]))))
        rows.append({**{k: str(v) for k, v in params.items()}, "_params": params,
                     "cv_rmse": float(np.mean(fold_scores)), "cv_rmse_std": float(np.std(fold_scores)),
                     "fit_rmse": float(np.mean(train_scores))})
    res = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    lowest = res.iloc[0]
    se = lowest["cv_rmse_std"] / np.sqrt(len(folds))
    ok = res[res["cv_rmse"] <= lowest["cv_rmse"] + se]
    keyed = sorted(ok.index, key=lambda i: _simplicity_key(name, {**DEFAULTS[name], **res.loc[i, "_params"]}))
    pick = res.loc[keyed[0]]
    res["lowest_cv"] = res.index == 0
    res["chosen_1se"] = res.index == keyed[0]
    log(f"    {name:<12s} lowest cv={lowest['cv_rmse']:.5f} (+1SE={lowest['cv_rmse'] + se:.5f}) -> chosen "
        f"cv={pick['cv_rmse']:.5f} params={pick['_params']}  ({len(res)} combos)")
    return pick["_params"], res.drop(columns="_params")
