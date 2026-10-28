"""Task 1 (session close) pipeline for one round.

Same order as the 15-minute Task 1 (advanc/ml/task1_price/pipeline.py) and the same
selection, tuning and model code, applied to one row per trading day:
  1. dataset + chronological split (train / val / test days)
  2. forward + backward feature selection on train folds
  3. grid search per model on train folds (one-standard-error rule)
  4. fit on train, score val, pick the best model on val
  5. refit on train + val, score test once; Diebold-Mariano test against naive
  6. leakage / normalization / overfitting checks, figures
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from advanc.ml.task1_price.data.splits import day_folds  # noqa: E402
from advanc.ml.task1_price.evaluation import checks as C  # noqa: E402
from advanc.ml.task1_price.evaluation.metrics import direction_acc, mae, rmse, to_price  # noqa: E402
from advanc.ml.task1_price.evaluation.report import md_table  # noqa: E402
from advanc.ml.task1_price.models.factory import MODEL_NAMES, make_model  # noqa: E402
from advanc.ml.task1_price.selection.sfs import cv_rmse, run_selection  # noqa: E402
from advanc.ml.task1_price.tuning.search import grid_search  # noqa: E402
from advanc.ml.task1_price.visualization import plots as P  # noqa: E402
from advanc.ml.task1_session.config import N_TEST_DAYS, N_VAL_DAYS, RANDOM_STATE, RESULTS_DIR, TICKER  # noqa: E402
from advanc.ml.task1_session.data.daily import daily_table, load_hourly  # noqa: E402
from advanc.ml.task1_session.data.dataset import FEATURES, build_dataset, morning_rows, afternoon_rows  # noqa: E402
from advanc.ml.task1_session.evaluation.extra import diebold_mariano, exact_hit_rate, round_to_tick  # noqa: E402

ROUND_TITLE = {"morning": "forecast the next morning close (12:30) from the day close",
               "afternoon": "forecast the day close from the morning close (12:30)"}
KEY_PARAM = {"Ridge": "alpha", "RandomForest": "min_samples_leaf", "HistGB": "max_depth", "ANN": "alpha"}

# Smaller leaves than the 15-minute task: about 540 train rows here instead of 2-4 thousand.
GRIDS = {
    "Ridge": {"alpha": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]},
    "RandomForest": {"max_depth": [3, 5, 8], "min_samples_leaf": [5, 10, 20, 50],
                     "max_features": ["sqrt", 0.5, 1.0]},
    "HistGB": {"learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3],
               "min_samples_leaf": [10, 20, 50], "l2_regularization": [0.0, 1.0]},
    "ANN": {"hidden_layer_sizes": [(8,), (16,), (32, 16)], "alpha": [0.1, 1.0, 10.0, 100.0]},
}
FAST_GRIDS = {"Ridge": {"alpha": [1.0, 1000.0]}, "RandomForest": {"min_samples_leaf": [10, 50]},
              "HistGB": {"max_depth": [2, 3]}, "ANN": {"alpha": [1.0, 10.0]}}


@dataclass
class DaySplit:
    train_days: list
    val_days: list
    test_days: list

    def describe(self) -> str:
        f = lambda d: f"{len(d)} days {min(d).date()}..{max(d).date()}"  # noqa: E731
        return f"train {f(self.train_days)} | val {f(self.val_days)} | test {f(self.test_days)}"


def make_split(dates) -> DaySplit:
    days = sorted(pd.Timestamp(d) for d in pd.to_datetime(pd.Series(dates)).unique())
    return DaySplit(days[:-(N_VAL_DAYS + N_TEST_DAYS)], days[-(N_VAL_DAYS + N_TEST_DAYS):-N_TEST_DAYS],
                    days[-N_TEST_DAYS:])


def _fit(name, params, frame, feats):
    m = make_model(name, params)
    m.fit(frame[feats].values, frame["y_ret_bps"].values)
    return m


def _pred(model, frame, feats):
    return to_price(frame["close"].values, model.predict(frame[feats].values))


def _permutation_importance(model, val, feats, repeats=20):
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


def check_causal(round_name: str, bars: pd.DataFrame, frame: pd.DataFrame, n: int = 15) -> dict:
    """Leakage L1: rebuild sampled rows from the 1h bars that existed when the forecast
    was made (morning: up to the close of feature_date; afternoon: up to 12:30 of the
    target day) and compare with the rows built from the full history."""
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(frame), size=min(n, len(frame)), replace=False)
    feats = FEATURES[round_name]
    bad = []
    for i in idx:
        r = frame.iloc[i]
        fd = pd.Timestamp(r["feature_date"]).tz_localize(bars.index.tz)
        if round_name == "morning":
            cut = bars[bars.index < fd + pd.Timedelta(days=1)]
            day = daily_table(cut)
            again = morning_rows(day, next_date=r["date"]).iloc[-1]
        else:
            cut = bars[bars.index < fd + pd.Timedelta(hours=12, minutes=30)]
            day = daily_table(cut, partial_last_day=True)
            again = afternoon_rows(day).iloc[-1]
        if not C._same(again[feats].astype(float).values, r[feats].astype(float).values):
            bad.append(str(pd.Timestamp(r["date"]).date()))
    return {"check": "L1 features rebuilt from only the bars available at forecast time are identical",
            "passed": not bad, "detail": f"{len(idx)} sampled rows; mismatches: {bad or 'none'}"}


def timeline_plot(test, preds: dict, title, path):
    fig, ax = plt.subplots(figsize=(13, 4.5))
    x = pd.to_datetime(test["date"])
    ax.plot(x, test["y_price"], color="black", lw=1.4, marker="o", ms=3, label="actual")
    for name, p in preds.items():
        ax.plot(x, p, lw=1, marker=".", ms=3, label=name, color=P.COLORS.get(name))
    ax.set_ylabel("price (baht)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return P._save(fig, path)


def run_round(round_name: str, fast: bool = False, log=print) -> dict:
    out = RESULTS_DIR / round_name
    fig = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    log(f"\n=== {TICKER} Task 1 session close, round {round_name}: {ROUND_TITLE[round_name]} ===")

    bars = load_hourly()
    day = daily_table(bars)
    f = build_dataset(day, round_name)
    split = make_split(f["date"])
    train, val, test = (f[f["date"].isin(d)].reset_index(drop=True)
                        for d in (split.train_days, split.val_days, split.test_days))
    log(f"  rows train/val/test = {len(train)}/{len(val)}/{len(test)} | {split.describe()}")

    # 2. feature selection
    # day_folds compares plain date objects
    folds = day_folds(train["date"].dt.date, [d.date() for d in split.train_days])
    sel = run_selection(train, FEATURES[round_name], folds, log=log)
    feats = sel.chosen
    naive_cv = cv_rmse(train, [], folds)
    sel.forward.to_csv(out / "selection_forward.csv", index=False)
    sel.backward.to_csv(out / "selection_backward.csv", index=False)
    P.selection_curves(sel.forward, sel.backward, naive_cv, len(feats), sel.chosen_from,
                       f"{TICKER} {round_name} round: feature selection", fig / "feature_selection.png")
    log(f"  chosen {len(feats)} features ({sel.chosen_from}): {feats}")

    # 3. tuning
    grids = FAST_GRIDS if fast else GRIDS
    best_params, tuning = {}, {}
    for name in MODEL_NAMES:
        best_params[name], tuning[name] = grid_search(name, train, feats, folds, grids[name], log=log)
        tuning[name].to_csv(out / f"tuning_{name}.csv", index=False)
    P.validation_curves(tuning, KEY_PARAM, f"{TICKER} {round_name} round: CV RMSE vs key hyperparameter",
                        fig / "validation_curves.png")

    # 4-5. fit -> val, refit train+val -> test
    trval = pd.concat([train, val], ignore_index=True)
    drift = float(trval["y_ret_bps"].mean())
    preds = {"train": {}, "val": {}, "test": {}}
    fitted = {}
    for name in MODEL_NAMES:
        m = _fit(name, best_params[name], train, feats)
        fitted[name] = m
        preds["train"][name], preds["val"][name] = _pred(m, train, feats), _pred(m, val, feats)
        preds["test"][name] = _pred(_fit(name, best_params[name], trval, feats), test, feats)
    for part, frame in (("train", train), ("val", val), ("test", test)):
        preds[part]["naive"] = frame["close"].values.astype(float)
        mean = train["y_ret_bps"].mean() if part != "test" else drift
        preds[part]["drift"] = to_price(frame["close"].values, np.full(len(frame), mean))

    rows = []
    for name in MODEL_NAMES + ["naive", "drift"]:
        rows.append({"model": name,
                     "train_rmse": rmse(train["y_price"], preds["train"][name]),
                     "val_rmse": rmse(val["y_price"], preds["val"][name]),
                     "test_rmse": rmse(test["y_price"], preds["test"][name]),
                     "test_mae": mae(test["y_price"], preds["test"][name]),
                     "test_exact_hit": exact_hit_rate(test["y_price"], preds["test"][name]),
                     "test_dir_acc": direction_acc(test["close"], test["y_price"], preds["test"][name])})
    scores = pd.DataFrame(rows)
    naive = scores.set_index("model").loc["naive"]
    scores["test_vs_naive"] = scores["test_rmse"] / naive["test_rmse"]
    best = scores[scores["model"].isin(MODEL_NAMES)].sort_values("val_rmse").iloc[0]["model"]
    dm = diebold_mariano(test["y_price"], preds["test"][best], preds["test"]["naive"])
    log(scores.to_string(index=False))
    log(f"  best on val: {best} | DM vs naive on test: stat {dm['dm_stat']:.3f}, one-sided p {dm['p_value']:.3f}")

    # 6. checks
    checks = [check_causal(round_name, bars, f),
              {"check": "L2 target is the real price of the target session",
               "passed": bool(np.allclose(f["y_price"], f["close"] * (1 + f["y_ret_bps"] / 1e4))),
               "detail": "y_price = close * (1 + y_ret_bps / 10^4) on every row"},
              C.check_split(split),
              C.check_fit_scope(train["date"].iloc[np.concatenate([v for _, v in folds])], train["date"],
                                split.train_days),
              C.check_target_correlation(train, feats)]
    scaled = [n for n in ("Ridge", "ANN") if n in fitted]
    sc_check, sc_table = C.scaling_report(fitted[scaled[0]], train, {"val": val, "test": test}, feats)
    checks += [sc_check, C.overfit_check(scores, MODEL_NAMES),
               {"check": f"S1 chosen model ({best}) beats naive on test with DM one-sided p < 0.05",
                "passed": dm["p_value"] < 0.05,
                "detail": f"DM stat {dm['dm_stat']:.3f}, p {dm['p_value']:.3f}, n {dm['n']} test days"}]
    (out / "checks.md").write_text(f"# Checks: {round_name} round\n\n" + C.checks_markdown(checks, sc_table) + "\n")

    imp = _permutation_importance(fitted[best], val, feats)
    imp.to_csv(out / "permutation_importance.csv", index=False)
    P.permutation_importance_bar(imp, f"{TICKER} {round_name}: permutation importance on val ({best})",
                                 fig / "permutation_importance.png")
    P.rmse_bars(scores, f"{TICKER} {round_name} round: RMSE by model", fig / "rmse_by_model.png")
    P.train_val_test(scores[scores["model"].isin(MODEL_NAMES + ["naive"])],
                     f"{TICKER} {round_name} round: train / val / test RMSE", fig / "train_val_test.png")
    timeline_plot(test, {best: preds["test"][best], "naive": preds["test"]["naive"]},
                  f"{TICKER} {round_name} round, test days: actual vs forecast", fig / "test_timeline.png")

    out_pred = test[["date", "feature_date", "close", "y_price"]].copy()
    for name in MODEL_NAMES + ["naive"]:
        out_pred[f"pred_{name}"] = preds["test"][name]
    out_pred[f"pred_{best}_tick"] = round_to_tick(preds["test"][best])
    out_pred.to_csv(out / "test_predictions.csv", index=False)
    scores.to_csv(out / "scores.csv", index=False)
    chosen = {"round": round_name, "model": best, "params": best_params[best], "features": feats,
              "selection_from": sel.chosen_from, "train_days": len(split.train_days),
              "data_end": str(max(split.test_days).date()), "dm_vs_naive": dm,
              "test_rmse": float(scores.set_index("model").loc[best, "test_rmse"]),
              "naive_test_rmse": float(naive["test_rmse"])}
    (out / "chosen_model.json").write_text(json.dumps(chosen, indent=2, default=str))
    return {"round": round_name, "split": split, "scores": scores, "best": best, "dm": dm,
            "features": feats, "checks": checks, "params": best_params[best]}


def summary_markdown(results: list) -> str:
    lines = []
    for r in results:
        s = r["scores"].copy()
        lines += [f"### Round `{r['round']}`: {ROUND_TITLE[r['round']]}", "",
                  r["split"].describe(), "",
                  md_table(s[["model", "train_rmse", "val_rmse", "test_rmse", "test_vs_naive", "test_mae",
                              "test_exact_hit", "test_dir_acc"]]), "",
                  f"- chosen on val: **{r['best']}** {r['params']}",
                  f"- features ({len(r['features'])}): {', '.join(r['features'])}",
                  f"- Diebold-Mariano vs naive on test: stat {r['dm']['dm_stat']:.3f}, one-sided p = "
                  f"{r['dm']['p_value']:.3f}",
                  f"- checks passed: {sum(c['passed'] for c in r['checks'])}/{len(r['checks'])} "
                  f"(failed: {', '.join(c['check'].split()[0] for c in r['checks'] if not c['passed']) or 'none'})",
                  ""]
    return "\n".join(lines)
