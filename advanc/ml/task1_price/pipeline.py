"""Full Task 1 pipeline for one interval, plus the 1m vs 5m comparison and the cross-interval experiment.

Order inside `run_interval` (each step only sees the data it is allowed to see):
  1. dataset + day split (train / val / test)
  2. forward + backward feature selection on train folds
  3. grid search per model on train folds
  4. fit on train, score val, pick the best model on val
  5. refit on train + val, score test once
  6. leakage / normalization / overfitting checks, figures
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from advanc.ml.task1_price.config import RANDOM_STATE, RESULTS_DIR
from advanc.ml.task1_price.data.dataset import build_dataset
from advanc.ml.task1_price.data.splits import day_folds, make_split
from advanc.ml.task1_price.evaluation import checks as C
from advanc.ml.task1_price.evaluation.baselines import BASELINES, baseline_ret_bps
from advanc.ml.task1_price.evaluation.metrics import price_scores, rmse, to_price
from advanc.ml.task1_price.evaluation.report import md_table
from advanc.ml.task1_price.models.factory import FAST_GRIDS, GRIDS, MODEL_NAMES, make_model
from advanc.ml.task1_price.selection.sfs import cv_rmse, forward_selection, run_selection, subset_at_best
from advanc.ml.task1_price.tuning.search import grid_search
from advanc.ml.task1_price.visualization import plots as P

KEY_PARAM = {"Ridge": "alpha", "RandomForest": "min_samples_leaf", "HistGB": "max_depth", "ANN": "alpha"}
LEARNING_DAYS = {"1m": [1, 3, 5, 7, 9], "5m": [5, 10, 20, 40, 71]}


@dataclass
class IntervalResult:
    interval: str
    split: object
    features: list
    dropped_constant: list
    selection: object
    best_params: dict
    tuning: dict
    scores: pd.DataFrame
    best_model: str
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame
    checks: list = field(default_factory=list)


def _fit_predict(name, params, fit: pd.DataFrame, pred_parts: dict, feats):
    m = make_model(name, params)
    m.fit(fit[feats].values, fit["y_ret_bps"].values)
    return m, {k: to_price(p["close"].values, m.predict(p[feats].values)) for k, p in pred_parts.items()}


def _permutation_importance(model, val: pd.DataFrame, feats, repeats: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    X = val[feats].values.copy()
    base = rmse(val["y_price"], to_price(val["close"], model.predict(X)))
    rows = []
    for j, f in enumerate(feats):
        inc = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            inc.append(rmse(val["y_price"], to_price(val["close"], model.predict(Xp))) - base)
        rows.append({"feature": f, "importance": float(np.mean(inc)), "std": float(np.std(inc))})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def run_interval(interval: str, fast: bool = False, log=print) -> IntervalResult:
    out = RESULTS_DIR / interval
    fig = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    log(f"\n=== ADVANC Task 1 price, {interval} ===")

    ds = build_dataset(interval)
    f = ds.frame
    split = make_split(f["date"].unique())
    train = f[f["date"].isin(split.train_days)]
    val = f[f["date"].isin(split.val_days)]
    test = f[f["date"].isin(split.test_days)]
    log(f"  rows train/val/test = {len(train)}/{len(val)}/{len(test)} | {split.describe()}")

    candidates = [c for c in ds.features if train[c].std() > 0]
    dropped = [c for c in ds.features if c not in candidates]
    if dropped:
        log(f"  dropped constant features on train: {dropped}")

    # 2. feature selection (train folds only)
    folds = day_folds(train["date"], split.train_days)
    log("  feature selection (forward + backward) ...")
    sel = run_selection(train, candidates, folds, log=log)
    feats = sel.chosen
    naive_cv = cv_rmse(train, [], folds)
    sel.forward.to_csv(out / "selection_forward.csv", index=False)
    sel.backward.to_csv(out / "selection_backward.csv", index=False)
    (out / "selected_features.json").write_text(json.dumps({
        "chosen_from": sel.chosen_from, "chosen": feats, "cv_rmse": sel.chosen_cv_rmse,
        "best_forward": sel.best_forward, "best_backward": sel.best_backward,
        "naive_cv_rmse": naive_cv, "dropped_constant": dropped}, indent=2))
    P.selection_curves(sel.forward, sel.backward, naive_cv, len(feats), sel.chosen_from,
                       f"ADVANC {interval} feature selection", fig / "feature_selection.png")
    log(f"  chosen {len(feats)} features ({sel.chosen_from}): {feats}")

    # 3. tuning (train folds only)
    log("  tuning ...")
    grids = FAST_GRIDS if fast else GRIDS
    best_params, tuning = {}, {}
    for name in MODEL_NAMES:
        best_params[name], tuning[name] = grid_search(name, train, feats, folds, grids[name], log=log)
        tuning[name].to_csv(out / f"tuning_{name}.csv", index=False)
    (out / "best_params.json").write_text(json.dumps(best_params, indent=2, default=str))
    P.validation_curves(tuning, KEY_PARAM, f"ADVANC {interval}: CV RMSE vs key hyperparameter",
                        fig / "validation_curves.png")

    # 4. fit on train -> val ; 5. refit on train+val -> test
    trval = pd.concat([train, val])
    rows, val_pred, test_pred, fitted = [], {}, {}, {}
    for name in MODEL_NAMES:
        m, p = _fit_predict(name, best_params[name], train, {"train": train, "val": val}, feats)
        fitted[name] = m
        _, pt = _fit_predict(name, best_params[name], trval, {"test": test}, feats)
        val_pred[name], test_pred[name] = p["val"], pt["test"]
        rows.append({"model": name, "train_rmse": rmse(train["y_price"], p["train"]),
                     "val_rmse": rmse(val["y_price"], p["val"]), "test_rmse": rmse(test["y_price"], pt["test"])})
    for b in BASELINES:
        tr_p = to_price(train["close"], baseline_ret_bps(b, len(train), train["y_ret_bps"]))
        va_p = to_price(val["close"], baseline_ret_bps(b, len(val), train["y_ret_bps"]))
        te_p = to_price(test["close"], baseline_ret_bps(b, len(test), trval["y_ret_bps"]))
        val_pred[b], test_pred[b] = va_p, te_p
        rows.append({"model": b, "train_rmse": rmse(train["y_price"], tr_p),
                     "val_rmse": rmse(val["y_price"], va_p), "test_rmse": rmse(test["y_price"], te_p)})
    scores = pd.DataFrame(rows)
    naive_test = float(scores.loc[scores["model"] == "naive", "test_rmse"].iloc[0])
    naive_val = float(scores.loc[scores["model"] == "naive", "val_rmse"].iloc[0])
    extra = [price_scores(test["close"], test["y_price"], test_pred[n], naive_test) for n in scores["model"]]
    scores["test_mae"] = [e["mae"] for e in extra]
    scores["test_dir_acc"] = [e["dir_acc"] for e in extra]
    scores["val_vs_naive"] = scores["val_rmse"] / naive_val
    scores["test_vs_naive"] = scores["test_rmse"] / naive_test
    best_model = scores[scores["model"].isin(MODEL_NAMES)].sort_values("val_rmse").iloc[0]["model"]
    scores["picked_on_val"] = scores["model"] == best_model
    scores.to_csv(out / "scores.csv", index=False)
    log(md_table(scores[["model", "train_rmse", "val_rmse", "test_rmse", "test_vs_naive"]]))
    log(f"  best model on val: {best_model}")

    val_frame = val[["date", "session", "t_end", "t_target", "close", "y_price"]].copy()
    test_frame = test[["date", "session", "t_end", "t_target", "close", "y_price"]].copy()
    for n in scores["model"]:
        val_frame[n], test_frame[n] = val_pred[n], test_pred[n]
    val_frame.to_csv(out / "predictions_val.csv", index=False)
    test_frame.to_csv(out / "predictions_test.csv", index=False)

    # learning curve: most recent n train days -> val
    curve = []
    for n in [d for d in LEARNING_DAYS[interval] if d <= len(split.train_days)]:
        sub = train[train["date"].isin(split.train_days[-n:])]
        _, p = _fit_predict(best_model, best_params[best_model], sub, {"fit": sub, "val": val}, feats)
        curve.append({"n_days": n, "train_rmse": rmse(sub["y_price"], p["fit"]),
                      "val_rmse": rmse(val["y_price"], p["val"]), "naive_val_rmse": naive_val})
    curve = pd.DataFrame(curve)
    curve.to_csv(out / "learning_curve.csv", index=False)

    imp = _permutation_importance(fitted[best_model], val, feats)
    imp.to_csv(out / "permutation_importance.csv", index=False)

    # 6. checks
    log("  checks ...")
    checks = [
        C.check_causal_features(f, interval),
        C.check_labels(f),
        C.check_split(split),
        C.check_fit_scope(train["date"].iloc[np.concatenate([np.concatenate(fo) for fo in folds])].unique(),
                          train["date"].unique(), split.train_days),
        C.check_target_correlation(train, candidates),
    ]
    scale_check, scale_table = C.scaling_report(fitted["Ridge"], train, {"val": val, "test": test}, feats)
    checks.append(scale_check)
    checks.append(C.overfit_check(scores, MODEL_NAMES))
    (out / "checks.md").write_text(f"# Checks, ADVANC {interval}\n\n" + C.checks_markdown(checks, scale_table) + "\n")
    for c in checks:
        log(f"    [{'ok' if c['passed'] else 'FAIL'}] {c['check']}")

    # figures
    P.rmse_bars(scores, f"ADVANC {interval}: RMSE, models vs baselines", fig / "rmse_models_vs_baselines.png")
    P.train_val_test(scores[scores["model"].isin(MODEL_NAMES)], f"ADVANC {interval}: train / val / test RMSE",
                     fig / "overfitting_train_val_test.png")
    P.prediction_timeline(test_frame, {best_model: test_frame[best_model], "naive": test_frame["naive"]},
                          f"ADVANC {interval} test days: price at t+15 vs {best_model}", fig / "test_predictions.png")
    P.residuals(test_frame, {n: test_frame[n] for n in MODEL_NAMES + ["naive"]},
                f"ADVANC {interval}: test residuals", fig / "test_residuals.png")
    P.learning_curve(curve, f"ADVANC {interval}: {best_model} learning curve (train days -> val)",
                     fig / "learning_curve.png")
    P.permutation_importance_bar(imp, f"ADVANC {interval}: permutation importance ({best_model}, val)",
                                 fig / "permutation_importance.png")
    P.correlation_heatmap(train, candidates, f"ADVANC {interval}: feature correlation (train)",
                          fig / "feature_correlation.png")
    P.scaling_before_after(train, feats, fitted["Ridge"].named_steps["scale"],
                           f"ADVANC {interval}: normalization check", fig / "normalization.png")

    return IntervalResult(interval, split, feats, dropped, sel, best_params, tuning, scores, best_model,
                          val_frame, test_frame, checks)


def compare_intervals(res: dict, log=print) -> tuple[str, pd.DataFrame]:
    """Score the best model of each interval on the timestamps both intervals predict (every 5 minutes)."""
    out = RESULTS_DIR / "compare"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for part in ("val", "test"):
        a = getattr(res["1m"], f"{part}_frame")
        b = getattr(res["5m"], f"{part}_frame")
        common = a.merge(b[["t_end"]], on="t_end")
        common_b = b.merge(a[["t_end"]], on="t_end")
        for iv, frame in (("1m", common), ("5m", common_b)):
            r = res[iv]
            rows.append({"part": part, "interval": iv, "model": r.best_model, "n": len(frame),
                         "rmse": rmse(frame["y_price"], frame[r.best_model]),
                         "naive_rmse": rmse(frame["y_price"], frame["naive"])})
    t = pd.DataFrame(rows)
    t["vs_naive"] = t["rmse"] / t["naive_rmse"]
    wide = t.pivot(index=["interval", "model"], columns="part", values=["rmse", "naive_rmse", "vs_naive"])
    wide.columns = [f"{p}_{c}" for c, p in wide.columns]
    wide = wide.reset_index()
    main = wide.sort_values("val_rmse").iloc[0]["interval"]
    wide["main"] = wide["interval"] == main
    wide.to_csv(out / "interval_comparison.csv", index=False)
    plot_t = wide.assign(label=wide["interval"] + " " + wide["model"])
    P.compare_bars(plot_t.rename(columns={"val_rmse": "val_rmse", "test_rmse": "test_rmse"}), "label",
                   "1m vs 5m on the same timestamps (every 5 min)", out / "interval_comparison.png")
    log(f"\n=== 1m vs 5m (same timestamps) -> main interval: {main} (lower val RMSE)")
    log(md_table(wide))
    return main, wide


def cross_experiment(main: str, res: dict, log=print) -> pd.DataFrame:
    """Does adding features from the other interval help the main interval's best model?"""
    out = RESULTS_DIR / "compare"
    r = res[main]
    ds = build_dataset(main, with_cross=True)
    f = ds.frame
    split = make_split(f["date"].unique())
    train = f[f["date"].isin(split.train_days)]
    val = f[f["date"].isin(split.val_days)]
    test = f[f["date"].isin(split.test_days)]
    trval = pd.concat([train, val])
    folds = day_folds(train["date"], split.train_days)
    log(f"\n=== cross-interval features for {main} ({'5m -> 1m' if main == '1m' else '1m -> 5m'}) | {split.describe()}")
    path = forward_selection(train, r.features + ds.cross, folds, start=r.features, log=log)
    added = subset_at_best(path.assign(step=path["step"]), ds.cross, "forward")
    path.to_csv(out / "cross_forward.csv", index=False)

    # The main run's params were tuned on that run's train rows (5m: 71 days). The cross data can be
    # much smaller (1m exists for 18 days only), so each setting is re-tuned on this experiment's own
    # train folds with the same grid and the same 1-SE rule.
    name = r.best_model
    settings = {"without cross": r.features, "with all cross": r.features + ds.cross,
                "with selected cross": r.features + added}
    rows = []
    for label, feats in settings.items():
        params, _ = grid_search(name, train, feats, folds, GRIDS[name], log=log)
        _, p = _fit_predict(name, params, train, {"val": val}, feats)
        _, pt = _fit_predict(name, params, trval, {"test": test}, feats)
        rows.append({"setting": label, "n_features": len(feats), "cross_added": ", ".join(f for f in feats if f in ds.cross) or "-",
                     "params": ", ".join(f"{k}={v}" for k, v in params.items()),
                     "val_rmse": rmse(val["y_price"], p["val"]), "test_rmse": rmse(test["y_price"], pt["test"])})
    rows.append({"setting": "naive", "n_features": 0, "cross_added": "-", "params": "-",
                 "val_rmse": rmse(val["y_price"], val["close"]), "test_rmse": rmse(test["y_price"], test["close"])})
    t = pd.DataFrame(rows)
    t.insert(0, "model", name)
    t["split"] = split.describe()
    t.to_csv(out / "cross_features.csv", index=False)
    P.compare_bars(t, "setting", f"{main} {name}: with vs without {('5m' if main == '1m' else '1m')} features",
                   out / "cross_features.png")
    log(md_table(t.drop(columns="split")))
    return t
