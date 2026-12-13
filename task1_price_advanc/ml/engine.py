"""The ML method: pick features, tune, shrink, fit. One model learns both rounds together.

How the price is made
  1. pick at most 5 features per round (forward + backward selection with Ridge, after dropping
     near-duplicates with |corr| > 0.8)
  2. stack both rounds into one table with a session flag and fit the model on it
  3. pick lam: price sent = base + lam * predicted move, rounded to the SET tick
Steps 1-3 use inner cross-validation on past days only, with a 5-day gap between fit and
validation days so rolling features do not overlap.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..config import LAMBDAS, ML_MODEL, ML_WINDOW, ROUNDS, TICKER
from .data import load_bars, round_to_tick
from .features import HIST, RESEARCH_HIST, candidates
from .rows import build_rows

EMBARGO = 5        # days between fit and validation
SPAN = 250         # days used for selection and lam
MAX_FEATURES = 5
CORR_MAX = 0.8
ID = ["date", "round", "close", "y_price", "y_ret_bps"]
# Fixed, strongly regularized settings. Picking them by grid search on the inner days gave worse
# scores on all four stock x round pairs, so nothing is tuned here.
PARAMS = {"HistGB": {"max_depth": 1, "learning_rate": 0.03, "min_samples_leaf": 30}, "ANN": {"hidden": 4, "alpha": 1.0}}


# ---------------------------------------------------------------- models

class Ridge:
    """Ridge regression in NumPy on standardized X: w = (X'X + alpha I)^-1 X'(y - mean)."""

    def __init__(self, alpha: float = 100.0):
        self.alpha = float(alpha)

    def fit(self, X, y) -> "Ridge":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        Xs = (X - self.mean_) / self.scale_
        self.y_mean_ = y.mean()
        self.coef_ = np.linalg.solve(Xs.T @ Xs + self.alpha * np.eye(X.shape[1]), Xs.T @ (y - self.y_mean_))
        return self

    def predict(self, X) -> np.ndarray:
        return self.y_mean_ + (np.asarray(X, dtype=float) - self.mean_) / self.scale_ @ self.coef_


class ANN:
    """Neural network with one hidden layer, inputs and target standardized, mean of 3 seeds."""

    def __init__(self, hidden: int = 16, alpha: float = 1.0, seeds=(0, 1, 2)):
        self.hidden, self.alpha, self.seeds = hidden, alpha, seeds

    def fit(self, X, y) -> "ANN":
        self.sx = StandardScaler().fit(X)
        self.my, self.sy = float(np.mean(y)), float(np.std(y)) or 1.0
        Xs, ys = self.sx.transform(X), (np.asarray(y) - self.my) / self.sy
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.nets = [MLPRegressor(hidden_layer_sizes=(int(self.hidden),), alpha=self.alpha, learning_rate_init=0.005,
                                      max_iter=300, random_state=s).fit(Xs, ys) for s in self.seeds]
        return self

    def predict(self, X) -> np.ndarray:
        Xs = self.sx.transform(X)
        return self.my + self.sy * np.mean([n.predict(Xs) for n in self.nets], axis=0)


def make_model(name: str, params: dict | None = None):
    p = {k: v for k, v in (params or {}).items() if k != "lam"}
    if name == "Ridge":
        return Ridge(**p)
    if name == "ANN":
        return ANN(**p)
    if name == "HistGB":
        return HistGradientBoostingRegressor(max_iter=150, l2_regularization=1.0, early_stopping=False, random_state=0, **p)
    raise ValueError(name)


# ---------------------------------------------------------------- data

def load_frames() -> dict:
    """{round: rows with a known target and every candidate feature defined}, up to the last day
    whose closing auction is in the data (a half-downloaded day would give a wrong target)."""
    bars = load_bars(TICKER, "5m")
    closed = bars.index[bars.index.strftime("%H:%M") >= "16:35"][-1].normalize().tz_localize(None)
    out = {}
    for r in ROUNDS:
        feats = candidates(r)
        rows = build_rows(r).dropna(subset=["y_price"] + feats)[ID + feats]
        out[r] = rows[rows["date"] <= closed].reset_index(drop=True)
    return out


def stacked_columns(m_feats: list, a_feats: list) -> list:
    """Columns of the table both rounds share. s__x: same meaning in both rounds (afternoon name
    h_x); m__x / a__x: only that round has it, 0 on the other round's rows."""
    shared = [x for x in HIST + RESEARCH_HIST + ["dow"]
              if x in m_feats or ("h_" + x) in a_feats or (x == "dow" and "dow" in a_feats)]
    a_names = {"dow" if x == "dow" else "h_" + x for x in shared}
    return (["session"] + ["s__" + x for x in shared] + ["m__" + x for x in m_feats if x not in shared]
            + ["a__" + x for x in a_feats if x not in a_names])


def to_stacked(rows: pd.DataFrame, round_name: str, cols: list) -> pd.DataFrame:
    """Rows of one round in the stacked columns."""
    morning = round_name == "morning"
    out = {}
    for c in cols:
        kind, x = c[:3], c[3:]
        if c == "session":
            out[c] = np.full(len(rows), 0.0 if morning else 1.0)
        elif kind == "s__":
            out[c] = rows[x if morning or x == "dow" else "h_" + x].values
        else:
            out[c] = rows[x].values if (kind == "m__") == morning else np.zeros(len(rows))
    return pd.DataFrame(out, index=rows.index)


def stack(frames: dict, cols: list) -> pd.DataFrame:
    """Two rows per day (morning, afternoon); only days that have both."""
    days = set(frames["morning"]["date"]) & set(frames["afternoon"]["date"])
    parts = []
    for r in ROUNDS:
        f = frames[r][frames[r]["date"].isin(days)]
        parts.append(pd.concat([f[ID], to_stacked(f, r, cols)], axis=1))
    return pd.concat(parts).sort_values(["date", "session"], kind="stable").reset_index(drop=True)


def before(frame: pd.DataFrame, start, days: int | None) -> pd.DataFrame:
    """Rows of the last `days` days before `start` (None = all of them)."""
    d = np.unique(frame["date"].values)
    d = d[d < np.datetime64(pd.Timestamp(start))]
    return frame[frame["date"].isin(d if days is None else d[-days:])].reset_index(drop=True)


# ---------------------------------------------------------------- inner cross-validation

def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def inner_splits(days: np.ndarray, n: int = 3):
    """(validation days, last fit day allowed): expanding blocks with the embargo in between."""
    blocks = np.array_split(np.asarray(days), n + 1)
    for i in range(1, n + 1):
        past = days[days < blocks[i][0]]
        if len(past) > EMBARGO:
            yield blocks[i], past[-EMBARGO - 1]


def inner_moves(frame: pd.DataFrame, feats: list, model: str, params: dict | None, window: int | None):
    """Real price, base price and predicted move (baht) on the inner validation days."""
    dates = frame["date"].values
    all_days = np.unique(dates)
    X = frame[feats].values if feats else np.zeros((len(frame), 0))
    ys, cs, mv = [], [], []
    for val, last_fit in inner_splits(all_days):
        fit_days = all_days[all_days <= last_fit]
        fit_days = fit_days if window is None else fit_days[-window:]
        if len(fit_days) < 10:
            continue
        tr, te = np.isin(dates, fit_days), np.isin(dates, val)
        close = frame.loc[te, "close"].values
        bps = make_model(model, params).fit(X[tr], frame.loc[tr, "y_ret_bps"].values).predict(X[te]) if feats else np.zeros(te.sum())
        ys.append(frame.loc[te, "y_price"].values)
        cs.append(close)
        mv.append(close * bps / 1e4)
    if not ys:
        return np.array([]), np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(cs), np.concatenate(mv)


def cv_rmse(frame, feats, model, params, window) -> float:
    y, close, move = inner_moves(frame, feats, model, params, window)
    return rmse(y, close + move) if len(y) else np.inf


def decorrelate(frame: pd.DataFrame, cands: list) -> list:
    """Drop near-duplicates: keep the one that follows the target more closely."""
    if len(cands) < 2:
        return list(cands)
    rel = frame[cands].corrwith(frame["y_ret_bps"]).abs().fillna(0.0)
    cm = frame[cands].corr().abs().fillna(0.0)
    kept: list = []
    for c in sorted(cands, key=lambda c: (-rel[c], cands.index(c))):
        if all(cm.loc[c, k] <= CORR_MAX for k in kept):
            kept.append(c)
    return [c for c in cands if c in kept]


def select_features(frame: pd.DataFrame, cands: list, window: int | None) -> list:
    """Forward selection, then backward elimination, on the inner RMSE of Ridge."""
    cands = decorrelate(frame, [c for c in cands if frame[c].std() > 0])
    best, chosen = cv_rmse(frame, [], "Ridge", None, window), []
    while len(chosen) < MAX_FEATURES:
        trial = {c: cv_rmse(frame, chosen + [c], "Ridge", None, window) for c in cands if c not in chosen}
        if not trial:
            break
        c, s = min(trial.items(), key=lambda kv: kv[1])
        if s >= best - 1e-9:
            break
        chosen.append(c)
        best = s
    while len(chosen) > 1:
        trial = {c: cv_rmse(frame, [x for x in chosen if x != c], "Ridge", None, window) for c in chosen}
        c, s = min(trial.items(), key=lambda kv: kv[1])
        if s >= best - 1e-9:
            break
        chosen.remove(c)
        best = s
    return chosen


def pick_lambda(y, close, move, lambdas) -> float:
    """Shrink factor with the lowest RMSE of the rounded price; on a tie the smaller one."""
    best, best_lam = np.inf, lambdas[0]
    for lam in lambdas if len(y) else ():
        r = rmse(y, round_to_tick(close + lam * move))
        if r < best - 1e-12:
            best, best_lam = r, lam
    return best_lam


# ---------------------------------------------------------------- the whole recipe

def model_window() -> int | None:
    """The stacked model uses the longer window of the two rounds."""
    return None if None in ML_WINDOW.values() else max(ML_WINDOW.values())


def design(frames: dict, start, models=None) -> dict:
    """Features, columns and lam of each model, from days before `start` only."""
    feats = {r: select_features(before(frames[r], start, SPAN), candidates(r), ML_WINDOW[r]) for r in ROUNDS}
    cols = stacked_columns(feats["morning"], feats["afternoon"])
    hist = before(stack(frames, cols), start, SPAN)
    params = {}
    for m in sorted(set(models or ML_MODEL.values())):
        p = PARAMS[m]
        params[m] = {**p, "lam": pick_lambda(*inner_moves(hist, cols, m, p, model_window()), LAMBDAS[m])}
    return {"features": feats, "columns": cols, "params": params}


def fit(stacked: pd.DataFrame, cols: list, model: str, params: dict, start):
    """Model fitted on the window of days before `start`."""
    tr = before(stacked, start, model_window())
    return make_model(model, params).fit(tr[cols].values, tr["y_ret_bps"].values)


def price(base, move_bps, lam: float) -> np.ndarray:
    base = np.atleast_1d(np.asarray(base, dtype=float))
    return round_to_tick(base + lam * base * np.asarray(move_bps, dtype=float) / 1e4)
