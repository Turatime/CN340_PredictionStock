"""Automatic checks for data leakage, normalization and overfitting.

Each check returns a dict with `check`, `passed` and `detail`, and run.py writes
them to results/<interval>/checks.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_price.config import BAR_MINUTES, RANDOM_STATE
from advanc.ml.task1_price.data.loader import load_bars, to_session_grid
from advanc.ml.task1_price.data.targets import label_is_exact
from advanc.ml.task1_price.evaluation.report import md_table
from advanc.ml.task1_price.features.build import FEATURE_NAMES, build_features
from advanc.ml.task1_price.features.cross import cross_features


def _same(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return bool(np.all((np.isclose(a, b, rtol=1e-9, atol=1e-12)) | (np.isnan(a) & np.isnan(b))))


def check_causal_features(frame: pd.DataFrame, interval: str, n: int = 25) -> dict:
    """Leakage L1: rebuild features from raw bars that had closed by time t and compare.

    If any feature used a later bar, the value computed from the truncated data
    would differ from the value in the full dataset.
    """
    raw = load_bars(interval)
    bar = pd.Timedelta(minutes=BAR_MINUTES[interval])
    rng = np.random.default_rng(RANDOM_STATE)
    rows = frame.index[rng.choice(len(frame), size=min(n, len(frame)), replace=False)]
    bad = []
    for t in rows:
        t_end = frame.loc[t, "t_end"]
        raw_cut = raw[raw.index + bar <= t_end]
        g = to_session_grid(raw_cut, interval)
        g = g[g.index <= t]
        f = build_features(g, interval)
        if not _same(f.loc[t, FEATURE_NAMES].values, frame.loc[t, FEATURE_NAMES].values):
            bad.append(str(t))
    return {"check": "L1 features only use bars closed by prediction time",
            "passed": not bad, "detail": f"{len(rows)} random rows rebuilt from truncated data; mismatches: {bad or 'none'}"}


def check_causal_cross(frame: pd.DataFrame, interval: str, cross_cols: list, n: int = 25) -> dict:
    """Leakage L1b: same test for the other-interval features."""
    other = "5m" if interval == "1m" else "1m"
    raw = load_bars(other)
    bar = pd.Timedelta(minutes=BAR_MINUTES[other])
    rng = np.random.default_rng(RANDOM_STATE + 1)
    rows = frame.index[rng.choice(len(frame), size=min(n, len(frame)), replace=False)]
    bad = []
    for t in rows:
        sub = frame.loc[[t]]
        cut = raw[raw.index + bar <= sub["t_end"].iloc[0]]
        x = cross_features(sub, interval, other_raw=cut)
        if not _same(x[cross_cols].values[0], sub[cross_cols].values[0]):
            bad.append(str(t))
    return {"check": f"L1b {other} cross features only use bars closed by prediction time",
            "passed": not bad, "detail": f"{len(rows)} random rows; mismatches: {bad or 'none'}"}


def check_labels(frame: pd.DataFrame) -> dict:
    """Leakage L2: target is exactly 15 minutes ahead and in the same date and session."""
    same_day = (frame["t_target"].dt.date == frame["date"]).all()
    lunch_ok = ~((frame["session"] == "morning") & (frame["t_target"].dt.hour >= 13)).any()
    ok = label_is_exact(frame) and bool(same_day) and bool(lunch_ok)
    return {"check": "L2 target is t+15 min in the same session (no lunch/overnight crossing)",
            "passed": ok, "detail": f"exact horizon={label_is_exact(frame)}, same day={bool(same_day)}, no lunch crossing={bool(lunch_ok)}"}


def check_split(split) -> dict:
    """Leakage L3: train < val < test in time and no shared day."""
    tr, va, te = set(split.train_days), set(split.val_days), set(split.test_days)
    ordered = max(tr) < min(va) and max(va) < min(te)
    disjoint = not (tr & va or tr & te or va & te)
    return {"check": "L3 split is chronological and days do not overlap",
            "passed": ordered and disjoint, "detail": split.describe()}


def check_fit_scope(selection_days, tuning_days, train_days) -> dict:
    """Leakage L4: feature selection and tuning only saw train days."""
    ok = set(selection_days) <= set(train_days) and set(tuning_days) <= set(train_days)
    return {"check": "L4 feature selection and tuning used train days only",
            "passed": ok, "detail": f"selection days {len(set(selection_days))}, tuning days {len(set(tuning_days))}, train days {len(set(train_days))}"}


def check_target_correlation(train: pd.DataFrame, feats: list, limit: float = 0.5) -> dict:
    """Leakage L5: a feature that is almost the target is a red flag."""
    corr = train[feats].corrwith(train["y_ret_bps"]).abs().sort_values(ascending=False)
    flagged = corr[corr > limit]
    top = ", ".join(f"{k}={v:.3f}" for k, v in corr.head(3).items())
    return {"check": f"L5 no feature correlates with the target above {limit}",
            "passed": flagged.empty, "detail": f"highest |corr| on train: {top}"}


def scaling_report(model, train: pd.DataFrame, others: dict, feats: list) -> tuple[dict, pd.DataFrame]:
    """Normalization: the scaler inside the pipeline was fitted on train rows only.

    Returns a check dict and a table with the standardized mean/std of each split
    (train should be 0/1, val/test drift a little).
    """
    scaler = model.named_steps["scale"]
    fitted_on_train = np.allclose(scaler.mean_, train[feats].mean().values) and \
        np.allclose(scaler.scale_, train[feats].std(ddof=0).replace(0, 1).values)
    rows = []
    for name, part in {"train": train, **others}.items():
        z = scaler.transform(part[feats].values)
        rows.append({"split": name, "mean_of_means": float(np.mean(z.mean(axis=0))),
                     "max_abs_mean": float(np.max(np.abs(z.mean(axis=0)))),
                     "mean_std": float(np.mean(z.std(axis=0)))})
    raw_std = train[feats].std()
    detail = (f"scaler mean/scale equal train stats: {fitted_on_train}; raw feature std ranges "
              f"{raw_std.min():.2e} to {raw_std.max():.2e} (ratio {raw_std.max() / max(raw_std.min(), 1e-12):.0f}x)")
    return {"check": "N1 StandardScaler fitted on train only (Ridge/ANN)", "passed": bool(fitted_on_train),
            "detail": detail}, pd.DataFrame(rows)


def overfit_check(scores: pd.DataFrame, models: list, limit: float = 0.10) -> dict:
    """Overfitting O1: compare each model's gain over naive on train with its gain on val.

    The raw train/val RMSE ratio is misleading here because the val days can be
    more volatile than the train days for every model, including naive. So the
    check uses skill = 1 - RMSE(model) / RMSE(naive) on each split. A model that
    beats naive by much more on train than on val has learned train noise.
    """
    s = scores.set_index("model")
    rows, flagged = [], []
    for m in models:
        sk_tr = 1 - s.loc[m, "train_rmse"] / s.loc["naive", "train_rmse"]
        sk_va = 1 - s.loc[m, "val_rmse"] / s.loc["naive", "val_rmse"]
        rows.append(f"{m} train {sk_tr:+.1%} / val {sk_va:+.1%}")
        if sk_tr - sk_va > limit or sk_va < 0:
            flagged.append(m)
    return {"check": f"O1 skill over naive on train minus skill on val <= {limit:.0%} and val skill > 0",
            "passed": not flagged, "detail": f"{'; '.join(rows)}; flagged: {flagged or 'none'}"}


def checks_markdown(checks: list, scaling_table: pd.DataFrame | None = None) -> str:
    lines = ["| Check | Passed | Detail |", "|---|---|---|"]
    for c in checks:
        lines.append(f"| {c['check']} | {'yes' if c['passed'] else 'NO'} | {c['detail']} |")
    if scaling_table is not None:
        lines += ["", "Standardized features per split (scaler fitted on train):", "",
                  md_table(scaling_table)]
    return "\n".join(lines)
