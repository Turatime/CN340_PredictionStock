"""Forward and backward sequential feature selection.

Same idea as scikit-learn's SequentialFeatureSelector (Ferri et al. 1994; Guyon
and Elisseeff 2003, "An Introduction to Variable and Feature Selection", JMLR 3),
written by hand so every step's score is kept for the plots. Each subset is
scored by mean price RMSE (baht) over the day-blocked folds inside the train
days only, so the val and test days never influence the choice.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from advanc.ml.task1_price.evaluation.metrics import rmse, to_price
from advanc.ml.task1_price.models.factory import selector_model


@dataclass
class SelectionResult:
    forward: pd.DataFrame   # step, n_features, feature (added), cv_rmse
    backward: pd.DataFrame  # step, n_features, feature (removed), cv_rmse
    best_forward: list
    best_backward: list
    chosen: list
    chosen_from: str
    chosen_cv_rmse: float


def cv_rmse(frame: pd.DataFrame, feats: list, folds, model_fn=selector_model) -> float:
    if not feats:
        # no feature = predict zero return (naive)
        return float(np.mean([rmse(frame["y_price"].values[v], frame["close"].values[v]) for _, v in folds]))
    X = frame[feats].values
    y = frame["y_ret_bps"].values
    scores = []
    for fit_idx, val_idx in folds:
        m = model_fn()
        m.fit(X[fit_idx], y[fit_idx])
        pred = to_price(frame["close"].values[val_idx], m.predict(X[val_idx]))
        scores.append(rmse(frame["y_price"].values[val_idx], pred))
    return float(np.mean(scores))


def forward_selection(frame, candidates, folds, start=None, log=print, model_fn=selector_model) -> pd.DataFrame:
    chosen = list(start or [])
    pool = [c for c in candidates if c not in chosen]
    rows = [{"step": 0, "n_features": len(chosen), "feature": "(start)", "cv_rmse": cv_rmse(frame, chosen, folds, model_fn)}]
    step = 0
    while pool:
        step += 1
        scores = {c: cv_rmse(frame, chosen + [c], folds, model_fn) for c in pool}
        best = min(scores, key=scores.get)
        chosen.append(best)
        pool.remove(best)
        rows.append({"step": step, "n_features": len(chosen), "feature": best, "cv_rmse": scores[best]})
        log(f"    forward  {step:2d}: +{best:<20s} cv_rmse={scores[best]:.5f}")
    return pd.DataFrame(rows)


def backward_selection(frame, candidates, folds, log=print, model_fn=selector_model) -> pd.DataFrame:
    chosen = list(candidates)
    rows = [{"step": 0, "n_features": len(chosen), "feature": "(all)", "cv_rmse": cv_rmse(frame, chosen, folds, model_fn)}]
    step = 0
    while len(chosen) > 1:
        step += 1
        scores = {c: cv_rmse(frame, [x for x in chosen if x != c], folds, model_fn) for c in chosen}
        drop = min(scores, key=scores.get)
        chosen.remove(drop)
        rows.append({"step": step, "n_features": len(chosen), "feature": drop, "cv_rmse": scores[drop]})
        log(f"    backward {step:2d}: -{drop:<20s} cv_rmse={scores[drop]:.5f}")
    return pd.DataFrame(rows)


def subset_at_best(path: pd.DataFrame, candidates, direction: str) -> list:
    """Feature set at the step with the lowest CV RMSE (fewer features wins a tie)."""
    best = path.sort_values(["cv_rmse", "n_features"]).iloc[0]
    if direction == "forward":
        added = path[(path["step"] >= 1) & (path["step"] <= best["step"])]["feature"].tolist()
        return added
    removed = path[(path["step"] >= 1) & (path["step"] <= best["step"])]["feature"].tolist()
    return [c for c in candidates if c not in removed]


def run_selection(frame, candidates, folds, log=print, model_fn=selector_model) -> SelectionResult:
    fwd = forward_selection(frame, candidates, folds, log=log, model_fn=model_fn)
    bwd = backward_selection(frame, candidates, folds, log=log, model_fn=model_fn)
    bf, bb = subset_at_best(fwd, candidates, "forward"), subset_at_best(bwd, candidates, "backward")
    sf, sb = cv_rmse(frame, bf, folds, model_fn), cv_rmse(frame, bb, folds, model_fn)
    if not bf:
        bf = [fwd.iloc[1]["feature"]]
        sf = cv_rmse(frame, bf, folds, model_fn)
    chosen, src, score = (bf, "forward", sf) if (sf, len(bf)) <= (sb, len(bb)) else (bb, "backward", sb)
    return SelectionResult(fwd, bwd, bf, bb, chosen, src, score)
