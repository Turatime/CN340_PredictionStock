"""All figures for Task 1. Every function saves one PNG and returns its path."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"Ridge": "#4C72B0", "RandomForest": "#55A868", "HistGB": "#C44E52", "ANN": "#8172B2",
          "naive": "#7f7f7f", "drift": "#bcbd22"}


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def selection_curves(fwd: pd.DataFrame, bwd: pd.DataFrame, naive_cv: float, chosen_n: int, chosen_from: str,
                     title: str, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, df, name in ((axes[0], fwd, "Forward"), (axes[1], bwd, "Backward")):
        ax.plot(df["n_features"], df["cv_rmse"], marker="o", color="#4C72B0")
        ax.axhline(naive_cv, color=COLORS["naive"], ls="--", label=f"naive (no model) {naive_cv:.4f}")
        best = df.sort_values(["cv_rmse", "n_features"]).iloc[0]
        ax.scatter([best["n_features"]], [best["cv_rmse"]], s=120, facecolors="none", edgecolors="red",
                   label=f"best: {int(best['n_features'])} features")
        for _, r in df.iterrows():
            if r["step"] >= 1:
                ax.annotate(("+" if name == "Forward" else "-") + r["feature"], (r["n_features"], r["cv_rmse"]),
                            fontsize=6, rotation=60, xytext=(0, 4), textcoords="offset points")
        ax.set_title(f"{name} selection")
        ax.set_xlabel("number of features")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("CV RMSE on train folds (baht)")
    fig.suptitle(f"{title} (chosen: {chosen_from}, {chosen_n} features)")
    return _save(fig, path)


def rmse_bars(scores: pd.DataFrame, title: str, path):
    """scores: rows = model/baseline, columns val_rmse, test_rmse."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(scores))
    ax.bar(x - 0.2, scores["val_rmse"], 0.4, label="val", color="#9ecae1")
    ax.bar(x + 0.2, scores["test_rmse"], 0.4, label="test", color="#3182bd")
    for i, r in enumerate(scores.itertuples()):
        ax.text(i + 0.2, r.test_rmse, f"{r.test_rmse:.3f}", ha="center", va="bottom", fontsize=8)
    naive = scores.loc[scores["model"] == "naive", "test_rmse"]
    if len(naive):
        ax.axhline(float(naive.iloc[0]), color=COLORS["naive"], ls="--", lw=1, label="naive test")
    ax.set_xticks(x)
    ax.set_xticklabels(scores["model"])
    lo = min(scores["val_rmse"].min(), scores["test_rmse"].min())
    ax.set_ylim(lo * 0.9, max(scores["val_rmse"].max(), scores["test_rmse"].max()) * 1.05)
    ax.set_ylabel("RMSE (baht)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def train_val_test(scores: pd.DataFrame, title: str, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(scores))
    for off, col, c in ((-0.27, "train_rmse", "#fdae6b"), (0, "val_rmse", "#9ecae1"), (0.27, "test_rmse", "#3182bd")):
        ax.bar(x + off, scores[col], 0.27, label=col.replace("_rmse", ""), color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(scores["model"])
    ax.set_ylabel("RMSE (baht)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def prediction_timeline(test: pd.DataFrame, preds: dict, title: str, path):
    """Actual price at t+15 vs predictions on the test days (x = row order, day borders marked)."""
    days = sorted(test["date"].unique())
    fig, axes = plt.subplots(len(days), 1, figsize=(13, 2.6 * len(days)), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, days):
        for k, sess in enumerate(("morning", "afternoon")):  # separate lines so lunch is not bridged
            m = ((test["date"] == d) & (test["session"] == sess)).values
            t = test.loc[m, "t_target"]
            ax.plot(t, test.loc[m, "y_price"], color="black", lw=1.2, label="actual price at t+15" if k == 0 else None)
            for name, p in preds.items():
                ax.plot(t, np.asarray(p)[m], lw=0.9, alpha=0.85, color=COLORS.get(name),
                        label=name if k == 0 else None)
        ax.set_title(str(d), fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=4)
    fig.suptitle(title)
    return _save(fig, path)


def residuals(test: pd.DataFrame, preds: dict, title: str, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.arange(-6.5, 6.6, 0.5)
    for name, p in preds.items():
        ax.hist(test["y_price"].values - np.asarray(p), bins=bins, histtype="step", lw=1.5,
                color=COLORS.get(name), label=name)
    ax.set_xlabel("actual - predicted (baht)")
    ax.set_ylabel("rows")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, path)


def learning_curve(curve: pd.DataFrame, title: str, path):
    """curve: n_days, train_rmse, val_rmse, naive_val_rmse."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(curve["n_days"], curve["train_rmse"], marker="o", label="train")
    ax.plot(curve["n_days"], curve["val_rmse"], marker="o", label="val")
    ax.axhline(curve["naive_val_rmse"].iloc[0], color=COLORS["naive"], ls="--", label="naive val")
    ax.set_xlabel("train days used (most recent before val)")
    ax.set_ylabel("RMSE (baht)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, path)


def validation_curves(tuning: dict, key_param: dict, title: str, path):
    """One panel per model: CV RMSE against its key hyperparameter (best of the other params)."""
    names = [n for n in key_param if n in tuning]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        res, p = tuning[name], key_param[name]
        if p not in res.columns:
            ax.set_visible(False)
            continue
        best = res.groupby(p).agg(cv=("cv_rmse", "min"), fit=("fit_rmse", "min")).reset_index()
        num = pd.to_numeric(best[p], errors="coerce")
        order = num if num.notna().all() else best[p].map(lambda v: (len(str(v)), str(v)))
        best = best.iloc[np.argsort(order.values, kind="stable")].reset_index(drop=True)
        x = np.arange(len(best))
        ax.plot(x, best["cv"], marker="o", label="CV (held-out days)", color=COLORS.get(name))
        ax.plot(x, best["fit"], marker="s", ls="--", label="fit days", color="#999999")
        ax.set_xticks(x)
        ax.set_xticklabels(best[p], rotation=30, fontsize=8)
        ax.set_title(f"{name}: {p}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("RMSE (baht)")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    return _save(fig, path)


def correlation_heatmap(train: pd.DataFrame, feats: list, title: str, path):
    cols = feats + ["y_ret_bps"]
    c = train[cols].corr().values
    fig, ax = plt.subplots(figsize=(0.45 * len(cols) + 3, 0.45 * len(cols) + 2))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=7)
    ax.set_yticklabels(cols, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(title)
    return _save(fig, path)


def permutation_importance_bar(imp: pd.DataFrame, title: str, path):
    imp = imp.sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(imp) + 1.5))
    ax.barh(imp["feature"], imp["importance"], xerr=imp["std"], color="#55A868")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("RMSE increase on val when the feature is shuffled (baht)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def scaling_before_after(train: pd.DataFrame, feats: list, scaler, title: str, path):
    raw_std = train[feats].std().values
    z_std = scaler.transform(train[feats].values).std(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.3 * len(feats) + 2))
    axes[0].barh(feats, raw_std, color="#fdae6b")
    axes[0].set_xscale("log")
    axes[0].set_title("before scaling: std of each feature (log scale)")
    axes[1].barh(feats, z_std, color="#3182bd")
    axes[1].set_xlim(0, 1.5)
    axes[1].set_title("after StandardScaler (fit on train): std")
    fig.suptitle(title)
    return _save(fig, path)


def compare_bars(table: pd.DataFrame, group_col: str, title: str, path, value_cols=("val_rmse", "test_rmse")):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(table))
    w = 0.8 / len(value_cols)
    for i, col in enumerate(value_cols):
        ax.bar(x + (i - (len(value_cols) - 1) / 2) * w, table[col], w, label=col.replace("_rmse", ""))
        for j, v in enumerate(table[col]):
            ax.text(x[j] + (i - (len(value_cols) - 1) / 2) * w, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(table[group_col], fontsize=8)
    lo = table[list(value_cols)].min().min()
    ax.set_ylim(lo * 0.9, table[list(value_cols)].max().max() * 1.05)
    ax.set_ylabel("RMSE (baht)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)
