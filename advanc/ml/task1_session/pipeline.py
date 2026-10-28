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
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from advanc.ml.task1_price.data.splits import day_folds  # noqa: E402
from advanc.ml.task1_price.evaluation import checks as C  # noqa: E402
from advanc.ml.task1_price.evaluation.metrics import direction_acc, mae, rmse, to_price  # noqa: E402
from advanc.ml.task1_price.evaluation.report import md_table  # noqa: E402
from advanc.ml.task1_price.models.factory import MODEL_NAMES, make_model  # noqa: E402
from advanc.ml.task1_price.selection.sfs import cv_rmse, run_selection  # noqa: E402
from advanc.ml.task1_price.tuning.search import grid_search  # noqa: E402
from advanc.ml.task1_price.visualization import plots as P  # noqa: E402
from advanc.ml.task1_session.config import (AFTERNOON_CUTOFF, MORNING_CUTOFF, N_TEST_DAYS, N_VAL_DAYS,  # noqa: E402
                                            RANDOM_STATE, RESULTS_DIR, TICKER, TZ)
from advanc.ml.task1_session.data.dataset import (Sources, afternoon_rows, build_dataset,  # noqa: E402
                                                  load_sources, morning_rows)
from advanc.ml.task1_session.features.build import ALL_GROUPS, feature_list  # noqa: E402
from advanc.ml.task1_session.evaluation.extra import diebold_mariano, exact_hit_rate, round_to_tick  # noqa: E402

ROUND_TITLE = {"morning": "forecast the next morning close (12:30); sent before 09:30",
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


class SmallSampleSelector(HistGradientBoostingRegressor):
    """Scores feature subsets like Task 1's selector, but the minimum leaf size follows the
    number of rows (10%, at least 5). With a fixed 50, a fold that fits on 40 days could not
    split at all and every subset scored the same."""

    def fit(self, X, y, sample_weight=None):
        self.min_samples_leaf = max(5, len(X) // 10)
        return super().fit(X, y, sample_weight)


def selector_model():
    return SmallSampleSelector(max_iter=100, learning_rate=0.05, max_depth=3, l2_regularization=1.0,
                               early_stopping=False, random_state=RANDOM_STATE)


@dataclass
class DaySplit:
    train_days: list
    val_days: list
    test_days: list

    def describe(self) -> str:
        f = lambda d: f"{len(d)} days {min(d).date()}..{max(d).date()}"  # noqa: E731
        return f"train {f(self.train_days)} | val {f(self.val_days)} | test {f(self.test_days)}"


def make_split(dates, n_val: int = N_VAL_DAYS, n_test: int = N_TEST_DAYS) -> DaySplit:
    days = sorted(pd.Timestamp(d) for d in pd.to_datetime(pd.Series(dates)).unique())
    return DaySplit(days[:-(n_val + n_test)], days[-(n_val + n_test):-n_test], days[-n_test:])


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


def _same_bps(a, b) -> bool:
    """Equal up to float noise. Dividend factors leave ~1e-12 bps residue on a zero return,
    which the strict check from the 15-minute task flags."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return bool(np.all(np.isclose(a, b, rtol=1e-9, atol=1e-6) | (np.isnan(a) & np.isnan(b))))


def check_causal(round_name: str, src: Sources, frame: pd.DataFrame, feats: list, n: int = 15) -> dict:
    """Leakage L1: rebuild sampled rows from only the bars that had started before the
    forecast time (morning round: 09:00 of the target day; afternoon: 12:30) and compare
    with the rows built from the full history."""
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(frame), size=min(n, len(frame)), replace=False)
    bad = []
    for i in idx:
        r = frame.iloc[i]
        d = pd.Timestamp(r["date"])
        if round_name == "morning":
            t = (d + pd.to_timedelta(MORNING_CUTOFF + ":00")).tz_localize(TZ)
            again = morning_rows(src.cut(t), next_date=d).iloc[-1]
        else:
            t = (d + pd.to_timedelta(AFTERNOON_CUTOFF + ":00")).tz_localize(TZ)
            again = afternoon_rows(src.cut(t), partial_last_day=True).iloc[-1]
        same_row = pd.Timestamp(again["date"]) == d
        if not same_row or not _same_bps(again[feats].astype(float).values, r[feats].astype(float).values) \
                or not np.isclose(again["close"], r["close"]):
            bad.append(str(d.date()))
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


def run_round(round_name: str, interval: str = "1h", groups=ALL_GROUPS, n_test: int = N_TEST_DAYS,
              n_val: int = N_VAL_DAYS, out=None, fast: bool = False, src: Sources | None = None, log=print) -> dict:
    """Test and val days are the last n_test / n_val target days of the 1h data, so every
    interval is scored on the same days. Train = earlier days where the interval has data."""
    out = out or RESULTS_DIR / round_name
    fig = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{round_name} | {interval} | {'+'.join(groups)}"
    log(f"\n=== {TICKER} Task 1 session close, {tag}: {ROUND_TITLE[round_name]} ===")

    src = src or load_sources(interval)
    cand = feature_list(round_name, groups)
    full_days = build_dataset(load_sources("1h") if interval != "1h" else src, round_name,
                              feature_list(round_name, ("base",)))["date"]
    split_all = make_split(full_days, n_val, n_test)
    f = build_dataset(src, round_name, cand)
    split = DaySplit([d for d in split_all.train_days if d in set(f["date"])], split_all.val_days,
                     split_all.test_days)
    train, val, test = (f[f["date"].isin(d)].reset_index(drop=True)
                        for d in (split.train_days, split.val_days, split.test_days))
    if len(val) != n_val or len(test) != n_test or len(split.train_days) < 2 * 4:
        raise ValueError(f"{tag}: not enough days (train {len(split.train_days)}, val {len(val)}, test {len(test)})")
    log(f"  rows train/val/test = {len(train)}/{len(val)}/{len(test)} | {split.describe()}")

    # 2. feature selection
    # day_folds compares plain date objects
    folds = day_folds(train["date"].dt.date, [d.date() for d in split.train_days])
    cand = [c for c in cand if train[c].std() > 0]
    sel = run_selection(train, cand, folds, log=log, model_fn=selector_model)
    feats = sel.chosen
    naive_cv = cv_rmse(train, [], folds, selector_model)
    sel.forward.to_csv(out / "selection_forward.csv", index=False)
    sel.backward.to_csv(out / "selection_backward.csv", index=False)
    P.selection_curves(sel.forward, sel.backward, naive_cv, len(feats), sel.chosen_from,
                       f"{TICKER} {tag}: feature selection", fig / "feature_selection.png")
    log(f"  chosen {len(feats)} features ({sel.chosen_from}): {feats}")

    # 3. tuning
    grids = FAST_GRIDS if fast else GRIDS
    best_params, tuning = {}, {}
    for name in MODEL_NAMES:
        best_params[name], tuning[name] = grid_search(name, train, feats, folds, grids[name], log=log)
        tuning[name].to_csv(out / f"tuning_{name}.csv", index=False)
    P.validation_curves(tuning, KEY_PARAM, f"{TICKER} {tag}: CV RMSE vs key hyperparameter",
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
        preds[part]["naive_raw"] = frame["base_raw"].values.astype(float)
        mean = train["y_ret_bps"].mean() if part != "test" else drift
        preds[part]["drift"] = to_price(frame["close"].values, np.full(len(frame), mean))

    rows = []
    for name in MODEL_NAMES + ["naive", "naive_raw", "drift"]:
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
    checks = [check_causal(round_name, src, f, feats),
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
    P.permutation_importance_bar(imp, f"{TICKER} {tag}: permutation importance on val ({best})",
                                 fig / "permutation_importance.png")
    P.rmse_bars(scores, f"{TICKER} {tag}: RMSE by model", fig / "rmse_by_model.png")
    P.train_val_test(scores[scores["model"].isin(MODEL_NAMES + ["naive"])],
                     f"{TICKER} {tag}: train / val / test RMSE", fig / "train_val_test.png")
    timeline_plot(test, {best: preds["test"][best], "naive": preds["test"]["naive"]},
                  f"{TICKER} {tag}, test days: actual vs forecast", fig / "test_timeline.png")

    out_pred = test[["date", "feature_date", "close", "base_raw", "y_price"]].copy()
    for name in MODEL_NAMES + ["naive"]:
        out_pred[f"pred_{name}"] = preds["test"][name]
    out_pred[f"pred_{best}_tick"] = round_to_tick(preds["test"][best])
    out_pred.to_csv(out / "test_predictions.csv", index=False)
    scores.to_csv(out / "scores.csv", index=False)
    chosen = {"round": round_name, "interval": interval, "groups": list(groups), "model": best, "params": best_params[best], "features": feats,
              "selection_from": sel.chosen_from, "train_days": len(split.train_days),
              "data_end": str(max(split.test_days).date()), "dm_vs_naive": dm,
              "test_rmse": float(scores.set_index("model").loc[best, "test_rmse"]),
              "naive_test_rmse": float(naive["test_rmse"])}
    (out / "chosen_model.json").write_text(json.dumps(chosen, indent=2, default=str))
    return {"round": round_name, "interval": interval, "groups": list(groups), "tag": tag,
            "split": split, "scores": scores, "best": best, "dm": dm,
            "features": feats, "checks": checks, "params": best_params[best]}


def summary_markdown(results: list) -> str:
    lines = []
    for r in results:
        s = r["scores"].copy()
        lines += [f"### `{r['tag']}`: {ROUND_TITLE[r['round']]}", "",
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
