"""Shared core of Task 1 ML for ADVANC and KBANK.

One row = one target day x one round. A model learns the move from the base price in
bps (`y_ret_bps`); the price sent is the base plus the move, rounded to the SET tick.

Walk-forward (outer): the days of a fold are forecast in blocks of STEP days; each block
is fitted on rows with date < block start only, keeping the last `window` days
(None = every earlier day). This is how the live run works (it refits on everything it
has), so there is no gap between train and the forecast day.

Inner CV (feature selection and tuning, done once at the start of each fold with rows
before the fold only): the last SPAN days are cut into 4 blocks; inner fold i validates
on block i and fits on the `window` days that end EMBARGO days before block i. The
embargo keeps rolling features (ret_5d, vola_20, ...) of fit and validation days from
overlapping (purging/embargo, Lopez de Prado 2018, ch. 7).
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from advanc.ml.task1_session.data.dataset import build_rows, load_sources
from advanc.ml.task1_session.evaluation.extra import round_to_tick, tick_size
from advanc.ml.task1_session.features.build import GROUPS, HIST, feature_list
from task1_ml.features import RESEARCH_HIST, add_research, research_candidates
from task1_ml.ridge import OwnRidge

TICKERS = ("ADVANC", "KBANK")
ROUNDS = ("morning", "afternoon")
INTERVAL = {"morning": "5m", "afternoon": "15m"}
END_DEV = pd.Timestamp("2026-10-28")   # days after this are the untouched live check
STEP = 5
N_FOLDS = 5
EMBARGO = 5
SPAN = 250
MIN_HISTORY = 125
CLIP = 3
RESULTS = Path(__file__).resolve().parent / "results"
ID = ["date", "round", "close", "y_price", "y_ret_bps"]

PRIMARY = ["Ridge", "RandomForest", "HistGB", "ANN"]
ARMS = PRIMARY + ["Ensemble", "StepLogit"]          # StepLogit: reference (the old way)
DEFAULTS = {"Ridge": {"alpha": 100.0}, "RandomForest": {"max_depth": 3, "min_samples_leaf": 10},
            "HistGB": {"max_depth": 2, "learning_rate": 0.03, "min_samples_leaf": 10}, "ANN": {"hidden": 16, "alpha": 1.0},
            "StepLogit": {"C": 0.05}}
GRID = {"Ridge": [{"alpha": a} for a in (1.0, 10.0, 100.0, 1000.0, 10000.0)],
        "RandomForest": [{"max_depth": d, "min_samples_leaf": l} for d in (2, 3, 5) for l in (5, 20)],
        "HistGB": [{"max_depth": d, "learning_rate": r} for d in (2, 3) for r in (0.03, 0.1)],
        "ANN": [{"hidden": h, "alpha": a} for h in (8, 32) for a in (0.1, 1.0, 10.0)],
        "StepLogit": [{"C": c} for c in (0.01, 0.05, 0.2)]}
# v3 (against overfitting, results/walkforward/v2/overfit_summary.csv): more regularized choices
# for the models that fit train far better than test
GRID_STRONG = {"Ridge": GRID["Ridge"],
               "RandomForest": [{"max_depth": d, "min_samples_leaf": l} for d in (2, 3, 5) for l in (10, 20, 40)],
               "HistGB": [{"max_depth": d, "learning_rate": r, "min_samples_leaf": 30}
                          for d in (1, 2, 3) for r in (0.03, 0.1)],
               "ANN": [{"hidden": h, "alpha": a} for h in (4, 8, 32) for a in (1.0, 10.0, 100.0)],
               "StepLogit": GRID["StepLogit"]}
GRIDS = {"v2": GRID, "strong": GRID_STRONG}
SHARED_BASE = HIST + RESEARCH_HIST + ["dow"]  # same meaning in both rounds (afternoon name: h_<x>)


# ---------------------------------------------------------------- data

def candidates(round_name: str) -> list:
    return feature_list(round_name, tuple(GROUPS[round_name])) + research_candidates(round_name)


@lru_cache(maxsize=None)
def _rows(ticker: str, round_name: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = build_rows(load_sources(INTERVAL[round_name], ticker), round_name)
        rows = add_research(rows, ticker, round_name, INTERVAL[round_name])
    rows["date"] = pd.to_datetime(rows["date"])
    return rows.replace([np.inf, -np.inf], np.nan).sort_values("date", kind="stable").reset_index(drop=True)


def load_frame(ticker: str, round_name: str, features: list | None = None) -> pd.DataFrame:
    """Rows with a known target and every requested feature defined (default: all candidates)."""
    feats = candidates(round_name) if features is None else list(features)
    rows = _rows(ticker, round_name)
    return rows.dropna(subset=["y_price"] + feats)[ID + feats].reset_index(drop=True)


def eval_days(frames: list, min_history: int = MIN_HISTORY, end=END_DEV) -> list:
    """Days in every frame, <= end, with at least min_history earlier days in every frame."""
    common = None
    first = pd.Timestamp.min
    for f in frames:
        d = np.array(sorted(pd.unique(f["date"])))
        common = set(d) if common is None else common & set(d)
        if len(d) <= min_history:
            return []
        first = max(first, pd.Timestamp(d[min_history]))
    return [pd.Timestamp(x) for x in sorted(common) if first <= pd.Timestamp(x) <= pd.Timestamp(end)]


def make_folds(days: list, n_folds: int = N_FOLDS) -> list:
    return [list(b) for b in np.array_split(np.array(days, dtype=object), n_folds)]


def parse_window(w) -> int | None:
    return None if w in (None, "all") else int(w)


# ---------------------------------------------------------------- models

class ANNRegressor:
    """MLP with one hidden layer, inputs and target standardized, mean of 3 seeds."""

    def __init__(self, hidden: int = 16, alpha: float = 1.0, seeds=(0, 1, 2)):
        self.hidden, self.alpha, self.seeds = hidden, alpha, seeds

    def fit(self, X, y):
        self.sx = StandardScaler().fit(X)
        self.my, self.sy = float(np.mean(y)), float(np.std(y)) or 1.0
        Xs, ys = self.sx.transform(X), (np.asarray(y) - self.my) / self.sy
        self.nets = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for s in self.seeds:
                self.nets.append(MLPRegressor(hidden_layer_sizes=(int(self.hidden),), alpha=self.alpha,
                                              learning_rate_init=0.005, max_iter=300, random_state=s).fit(Xs, ys))
        return self

    def predict(self, X):
        Xs = self.sx.transform(X)
        return self.my + self.sy * np.mean([n.predict(Xs) for n in self.nets], axis=0)


def make_model(name: str, params: dict | None = None):
    p = {**DEFAULTS[name], **(params or {})}
    if name == "Ridge":
        return OwnRidge(p["alpha"])
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=200, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                     max_features="sqrt", random_state=0, n_jobs=1)
    if name == "HistGB":
        return HistGradientBoostingRegressor(max_iter=150, learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                                             min_samples_leaf=p["min_samples_leaf"], l2_regularization=1.0,
                                             early_stopping=False,
                                             random_state=0)
    if name == "ANN":
        return ANNRegressor(p["hidden"], p["alpha"])
    if name == "StepLogit":
        return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(C=p["C"], max_iter=2000))])
    raise ValueError(name)


def _ticks(close) -> np.ndarray:
    return np.array([tick_size(float(c)) for c in close])


def fit_moves(models: list, params: dict | None, Xtr, tr: pd.DataFrame, Xte, te_close) -> dict:
    """Predicted move in baht (not rounded) of each model; "Ensemble" = mean of PRIMARY."""
    params = params or {}
    te_close = np.asarray(te_close, dtype=float)
    out = {}
    need = set(models) | (set(PRIMARY) if "Ensemble" in models else set())
    for name in need:
        if name in ("naive", "Ensemble"):
            continue
        if Xtr.shape[1] == 0:
            out[name] = np.zeros(len(te_close))
            continue
        if name == "StepLogit":
            tick_tr = _ticks(tr["close"])
            k = np.clip(np.round((tr["y_price"].values - tr["close"].values) / tick_tr), -CLIP, CLIP)
            if len(np.unique(k)) == 1:
                steps = np.full(len(te_close), k[0])
            else:
                m = make_model(name, params.get(name)).fit(Xtr, k)
                steps = m.predict_proba(Xte) @ m.classes_
            out[name] = steps * _ticks(te_close)
        else:
            m = make_model(name, params.get(name)).fit(Xtr, tr["y_ret_bps"].values)
            out[name] = te_close * m.predict(Xte) / 1e4
    if "Ensemble" in models:
        out["Ensemble"] = np.mean([out[n] for n in PRIMARY], axis=0)
    if "naive" in models:
        out["naive"] = np.zeros(len(te_close))
    return {n: out[n] for n in models}


def _train_days(all_days: np.ndarray, before, window: int | None, gap: int = 0) -> np.ndarray:
    past = all_days[all_days < before]
    if gap:
        past = past[:-gap] if len(past) > gap else past[:0]
    if window is not None:
        if len(past) < window:
            raise ValueError(f"window {window} needs {window} days before {pd.Timestamp(before).date()}, "
                             f"only {len(past)}")
        past = past[-window:]
    return past


def walk_forward(frame: pd.DataFrame, feats: list, days: list, models: list, window: int | None,
                 params: dict | None = None, step: int = STEP) -> dict:
    """Price sent (rounded to tick) for each row whose date is in `days`, in frame row order."""
    frame = frame.sort_values("date", kind="stable").reset_index(drop=True)
    dates = frame["date"].values
    all_days = np.unique(dates)
    udays = np.array(sorted(pd.to_datetime(days)), dtype="datetime64[ns]")
    X = frame[feats].values if feats else np.zeros((len(frame), 0))
    move = {m: np.full(len(frame), np.nan) for m in models}
    for start in range(0, len(udays), step):
        block = udays[start:start + step]
        tr = np.isin(dates, _train_days(all_days, block[0], window))
        te = np.isin(dates, block)
        if not te.any():
            continue
        got = fit_moves(models, params, X[tr], frame.loc[tr], X[te], frame.loc[te, "close"].values)
        for m in models:
            move[m][te] = got[m] * lam_of(params, m)
    keep = np.isin(dates, udays)
    close = frame["close"].values[keep]
    return {m: round_to_tick(close + move[m][keep]) for m in models}


# ---------------------------------------------------------------- scoring

def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def scores(y, pred, base) -> dict:
    r, n = rmse(y, pred), rmse(y, base)
    return {"rmse": r, "naive_rmse": n, "ratio": r / n if n > 0 else np.nan, "n": int(len(y))}


def fold_table(dates, y, pred, base, folds: list) -> pd.DataFrame:
    dates = pd.to_datetime(np.asarray(dates))
    rows = []
    for i, f in enumerate(folds, 1):
        m = dates.isin(pd.to_datetime(f))
        rows.append({"fold": i, **scores(y[m], pred[m], base[m])})
    rows.append({"fold": "all", **scores(y, pred, base)})
    return pd.DataFrame(rows)


def one_se(ratios) -> float:
    r = np.asarray(ratios, dtype=float)
    return float(np.std(r, ddof=1) / np.sqrt(len(r)))


# ---------------------------------------------------------------- inner CV, selection, tuning

def inner_splits(days: np.ndarray, n: int = 3, embargo: int = EMBARGO):
    """(validation days, last fit day allowed) for expanding blocked folds with an embargo."""
    blocks = np.array_split(np.asarray(days), n + 1)
    for i in range(1, n + 1):
        before = days[days < blocks[i][0]]
        if len(before) <= embargo:
            continue
        yield blocks[i], before[-embargo - 1]


def cv_rmse(frame: pd.DataFrame, feats: list, model: str, params: dict | None, window: int | None,
            embargo: int = EMBARGO) -> float:
    """Pooled RMSE (baht, not rounded) of inner folds; fit on `window` days ending before the embargo."""
    dates = frame["date"].values
    all_days = np.unique(dates)
    X = frame[feats].values if feats else np.zeros((len(frame), 0))
    err = []
    for val, last_fit in inner_splits(all_days, embargo=embargo):
        fit_days = all_days[all_days <= last_fit]
        if window is not None:
            fit_days = fit_days[-window:]
        if len(fit_days) < 10:
            continue
        tr, te = np.isin(dates, fit_days), np.isin(dates, val)
        mv = fit_moves([model], params, X[tr], frame.loc[tr], X[te], frame.loc[te, "close"].values)[model]
        err.append(frame.loc[te, "y_price"].values - (frame.loc[te, "close"].values + mv))
    if not err:
        return np.inf
    return float(np.sqrt(np.mean(np.concatenate(err) ** 2)))


def recent(frame: pd.DataFrame, before, span: int = SPAN) -> pd.DataFrame:
    """Rows of the last `span` days before `before`."""
    d = np.unique(frame["date"].values)
    d = d[d < np.datetime64(pd.Timestamp(before))][-span:]
    return frame[frame["date"].isin(d)].reset_index(drop=True)


def decorrelate(frame: pd.DataFrame, cands: list, corr_max: float | None) -> list:
    """Drop near-duplicate candidates: go through them from the most to the least correlated
    with the target (|corr| on these rows) and keep one only if its |corr| with every kept
    candidate is <= corr_max. None keeps all."""
    if corr_max is None or len(cands) < 2:
        return list(cands)
    rel = frame[cands].corrwith(frame["y_ret_bps"]).abs().fillna(0.0)
    cm = frame[cands].corr().abs().fillna(0.0)
    kept: list = []
    for c in sorted(cands, key=lambda c: (-rel[c], cands.index(c))):
        if all(cm.loc[c, k] <= corr_max for k in kept):
            kept.append(c)
    return [c for c in cands if c in kept]


def select_features(frame: pd.DataFrame, cands: list, window: int | None, max_feats: int = 15,
                    model: str = "Ridge", corr_max: float | None = None) -> list:
    """Forward selection then backward elimination on inner-CV RMSE (Ridge, default alpha).
    v3: corr_max drops near-duplicate candidates first, max_feats caps the size."""
    cands = [c for c in cands if frame[c].std() > 0]
    cands = decorrelate(frame, cands, corr_max)
    best = cv_rmse(frame, [], model, None, window)
    chosen: list = []
    while len(chosen) < max_feats:
        trial = {c: cv_rmse(frame, chosen + [c], model, None, window) for c in cands if c not in chosen}
        if not trial:
            break
        c, s = min(trial.items(), key=lambda kv: kv[1])
        if s >= best - 1e-9:
            break
        chosen.append(c)
        best = s
    while len(chosen) > 1:
        trial = {c: cv_rmse(frame, [x for x in chosen if x != c], model, None, window) for c in chosen}
        c, s = min(trial.items(), key=lambda kv: kv[1])
        if s >= best - 1e-9:
            break
        chosen.remove(c)
        best = s
    return chosen


def tune(frame: pd.DataFrame, feats: list, model: str, window: int | None, grid: dict | None = None) -> dict:
    """Grid value with the lowest inner-CV RMSE."""
    grid = GRID if grid is None else grid
    if not feats:
        return dict(DEFAULTS[model])
    res = [(cv_rmse(frame, feats, model, g, window), i) for i, g in enumerate(grid[model])]
    return dict(grid[model][min(res)[1]])


# ---------------------------------------------------------------- shrinkage toward naive (lambda)
# The price sent is close + lam * move, rounded to the tick. A small predicted move becomes
# a whole tick after rounding, so an unsure model hurts more than it helps; lam is picked on
# inner CV with the rounded RMSE (lam = 0 is naive). Campbell and Thompson (2008, RFS 21(4))
# show such restrictions toward the naive forecast help when the signal is weak.
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def lam_of(params: dict | None, model: str) -> float:
    return float(((params or {}).get(model) or {}).get("lam", 1.0))


def inner_moves(frame: pd.DataFrame, feats: list, models: list, params: dict | None, window: int | None,
                embargo: int = EMBARGO):
    """Pooled inner-CV (y_price, close, {model: move not shrunk})."""
    dates = frame["date"].values
    all_days = np.unique(dates)
    X = frame[feats].values if feats else np.zeros((len(frame), 0))
    ys, cs, mv = [], [], {m: [] for m in models}
    for val, last_fit in inner_splits(all_days, embargo=embargo):
        fit_days = all_days[all_days <= last_fit]
        if window is not None:
            fit_days = fit_days[-window:]
        if len(fit_days) < 10:
            continue
        tr, te = np.isin(dates, fit_days), np.isin(dates, val)
        got = fit_moves(models, params, X[tr], frame.loc[tr], X[te], frame.loc[te, "close"].values)
        ys.append(frame.loc[te, "y_price"].values)
        cs.append(frame.loc[te, "close"].values)
        for m in models:
            mv[m].append(got[m])
    if not ys:
        return np.array([]), np.array([]), {m: np.array([]) for m in models}
    return np.concatenate(ys), np.concatenate(cs), {m: np.concatenate(v) for m, v in mv.items()}


def pick_lambda(y, close, move) -> float:
    """Lambda with the lowest rounded RMSE; on a tie the smaller one (closer to naive)."""
    if len(y) == 0:
        return 0.0
    best, best_lam = np.inf, 0.0
    for lam in LAMBDAS:
        r = rmse(y, round_to_tick(close + lam * move))
        if r < best - 1e-12:
            best, best_lam = r, lam
    return best_lam


def add_lambdas(frame: pd.DataFrame, feats: list, params: dict, window: int | None) -> dict:
    """params with "lam" set for every arm (Ensemble included)."""
    y, close, mv = inner_moves(frame, feats, ARMS, params, window)
    out = {m: dict(params.get(m) or DEFAULTS.get(m, {})) for m in ARMS}
    for m in ARMS:
        out[m]["lam"] = pick_lambda(y, close, mv[m]) if feats else 0.0
    return out


# ---------------------------------------------------------------- unified (one model for both rounds)

def stack(morning: pd.DataFrame, afternoon: pd.DataFrame, m_feats: list, a_feats: list):
    """Two rows per day (session 0 = morning, 1 = afternoon). Shared features (same meaning
    in both rounds) get one column s__x; round-only features get m__x / a__x, set to 0 on
    the other round's rows (= session x feature interaction). Only days with both rows."""
    shared = [x for x in SHARED_BASE if x in m_feats or ("h_" + x) in a_feats or (x == "dow" and "dow" in a_feats)]
    a_name = {x: ("dow" if x == "dow" else "h_" + x) for x in shared}
    m_only = [x for x in m_feats if x not in shared]
    a_only = [x for x in a_feats if x not in a_name.values()]
    days = sorted(set(morning["date"]) & set(afternoon["date"]))
    mm = morning[morning["date"].isin(days)]
    aa = afternoon[afternoon["date"].isin(days)]

    def part(src, session, shared_src, own, other):
        out = src[["date", "close", "y_price", "y_ret_bps"]].copy()
        out["round"] = ROUNDS[session]
        out["session"] = float(session)
        for x in shared:
            out["s__" + x] = src[shared_src(x)].values
        for x in own:
            out[("m__" if session == 0 else "a__") + x] = src[x].values
        for x in other:
            out[("a__" if session == 0 else "m__") + x] = 0.0
        return out

    st = pd.concat([part(mm, 0, lambda x: x, m_only, a_only), part(aa, 1, lambda x: a_name[x], a_only, m_only)])
    st = st.sort_values(["date", "session"], kind="stable").reset_index(drop=True)
    cols = ["session"] + ["s__" + x for x in shared] + ["m__" + x for x in m_only] + ["a__" + x for x in a_only]
    return st, cols
