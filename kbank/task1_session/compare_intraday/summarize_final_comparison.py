"""Summarize frozen development predictions without fitting any models."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
BASELINE_DIR = RUN_DIR / "baseline_v1"
CLASSIC_DIR = RUN_DIR / "classic_ml_v1"
NEURAL_DIR = RUN_DIR / "neural_v1"
OUTPUT_DIR = RUN_DIR / "final_comparison_v1"
CUTOFF = "2026-10-21"
BOOTSTRAP_REPLICATES = 10_000
BLOCK_DAYS = 5
BOOTSTRAP_SEED = 271828

KEY_FIELDS = ("fold", "target_date", "target_timestamp")
MODEL_FILES = {
    "naive_close": BASELINE_DIR / "outer_predictions.csv",
    "drift": BASELINE_DIR / "outer_predictions.csv",
    "moving_average_3": BASELINE_DIR / "outer_predictions.csv",
    "ridge": CLASSIC_DIR / "outer_predictions.csv",
    "lasso": CLASSIC_DIR / "outer_predictions.csv",
    "random_forest": CLASSIC_DIR / "outer_predictions.csv",
    "xgboost": CLASSIC_DIR / "outer_predictions.csv",
    "rbf_svr": CLASSIC_DIR / "outer_predictions.csv",
    "ann": NEURAL_DIR / "ann_outer_predictions.csv",
    "cnn": NEURAL_DIR / "cnn_outer_predictions.csv",
}
PRIMARY_MODELS = tuple(MODEL_FILES)
BASELINES = ("naive_close", "drift", "moving_average_3")
CLASSIC_MODELS = ("ridge", "lasso", "random_forest", "xgboost", "rbf_svr")


def read_mean_predictions(path: Path, model: str) -> dict[tuple, dict]:
    result = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("seed", "mean") != "mean":
                continue
            if row["model"] != model:
                continue
            key = tuple(int(row[field]) if field == "fold" else row[field]
                        for field in KEY_FIELDS)
            if key in result:
                raise ValueError(f"Duplicate mean prediction for {model}: {key}")
            if row["target_date"] >= CUTOFF:
                raise ValueError(f"Prediction on or after sealed cutoff: {key}")
            result[key] = {
                "fold": int(row["fold"]),
                "date": row["target_date"],
                "timestamp": row["target_timestamp"],
                "base": float(row["base_close"]),
                "actual": float(row["actual_close"]),
                "predicted": float(row["predicted_close"]),
            }
    if not result:
        raise ValueError(f"No stored mean predictions for {model} in {path}")
    return result


def read_all_predictions() -> dict[str, dict[tuple, dict]]:
    predictions = {
        model: read_mean_predictions(path, model)
        for model, path in MODEL_FILES.items()
    }
    reference_keys = set(predictions["naive_close"])
    reference = predictions["naive_close"]
    for model, rows in predictions.items():
        if set(rows) != reference_keys:
            missing = len(reference_keys - set(rows))
            extra = len(set(rows) - reference_keys)
            raise ValueError(
                f"Prediction keys do not align for {model}: missing={missing}, extra={extra}"
            )
        for key in reference_keys:
            if (rows[key]["actual"] != reference[key]["actual"]
                    or rows[key]["base"] != reference[key]["base"]):
                raise ValueError(f"Base/actual prices do not align for {model}: {key}")
    return predictions


def load_inner_selected_classic() -> dict[int, str]:
    selected = {}
    with (CLASSIC_DIR / "inner_selections.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            fold = int(row["outer_fold"])
            model = row["model"]
            score = float(row["mean_inner_rmse"])
            previous = selected.get(fold)
            if previous is None or score < previous[0]:
                selected[fold] = (score, model)
    if set(selected) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected inner-validation selections for all five outer folds.")
    return {fold: item[1] for fold, item in selected.items()}


def make_group_selected(
    predictions: dict[str, dict[tuple, dict]], selected_classic: dict[int, str]
) -> dict[str, dict[tuple, dict]]:
    groups = {"classic_best_inner": {}, "ann": {}, "cnn": {}}
    for key, row in predictions["ann"].items():
        groups["ann"][key] = row
        groups["cnn"][key] = predictions["cnn"][key]
        selected_model = selected_classic[row["fold"]]
        groups["classic_best_inner"][key] = predictions[selected_model][key]
    return groups


def metric_row(model: str, fold: int | None, rows: dict[tuple, dict],
               naive: dict[tuple, dict], ma3: dict[tuple, dict],
               latest_change: dict[str, float]) -> dict:
    keys = [key for key, value in rows.items() if fold is None or value["fold"] == fold]
    actual = np.asarray([rows[key]["actual"] for key in keys], dtype=np.float64)
    predicted = np.asarray([rows[key]["predicted"] for key in keys], dtype=np.float64)
    naive_pred = np.asarray([naive[key]["predicted"] for key in keys], dtype=np.float64)
    ma3_pred = np.asarray([ma3[key]["predicted"] for key in keys], dtype=np.float64)
    mae = float(np.mean(np.abs(predicted - actual)))
    rmse = float(np.sqrt(np.mean(np.square(predicted - actual))))
    naive_mae = float(np.mean(np.abs(naive_pred - actual)))
    naive_rmse = float(np.sqrt(np.mean(np.square(naive_pred - actual))))
    ma3_mae = float(np.mean(np.abs(ma3_pred - actual)))
    ma3_rmse = float(np.sqrt(np.mean(np.square(ma3_pred - actual))))
    changed = np.asarray([
        rows[key]["actual"] != rows[key]["base"] for key in keys
    ], dtype=bool)
    if not changed.any():
        raise ValueError(f"No changed target prices for {model}, fold={fold}")
    bases = np.asarray([rows[key]["base"] for key in keys])
    changed_direction_accuracy = float(np.mean(
        (predicted[changed] > bases[changed]) == (actual[changed] > bases[changed])
    ))
    opposite_accuracy = float(np.mean([
        (latest_change[key[2]] < 0) == (rows[key]["actual"] > rows[key]["base"])
        for key, is_changed in zip(keys, changed) if is_changed
    ]))
    return {
        "scope": "pooled" if fold is None else "fold",
        "fold": "" if fold is None else fold,
        "model": model,
        "samples": len(keys),
        "mae": mae,
        "rmse": rmse,
        "mae_ratio_to_naive": mae / naive_mae,
        "rmse_ratio_to_naive": rmse / naive_rmse,
        "mae_ratio_to_ma3": mae / ma3_mae,
        "rmse_ratio_to_ma3": rmse / ma3_rmse,
        "changed_direction_accuracy": changed_direction_accuracy,
        "changed_direction_accuracy_minus_opposite_latest_pp":
            (changed_direction_accuracy - opposite_accuracy) * 100.0,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty output: {path}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted


def bootstrap_comparison(
    label: str,
    left_name: str,
    right_name: str,
    left: dict[tuple, dict],
    right: dict[tuple, dict],
    date_order: list[str],
    date_keys: dict[str, list[tuple]],
    block_samples: np.ndarray,
) -> dict:
    left_squared = np.asarray([
        [sum((left[key]["predicted"] - left[key]["actual"]) ** 2 for key in date_keys[date])
         for date in date_order]
    ], dtype=np.float64)
    right_squared = np.asarray([
        [sum((right[key]["predicted"] - right[key]["actual"]) ** 2 for key in date_keys[date])
         for date in date_order]
    ], dtype=np.float64)
    day_counts = np.asarray([len(date_keys[date]) for date in date_order], dtype=np.float64)
    left_abs = np.asarray([
        [sum(abs(left[key]["predicted"] - left[key]["actual"]) for key in date_keys[date])
         for date in date_order]
    ], dtype=np.float64)
    right_abs = np.asarray([
        [sum(abs(right[key]["predicted"] - right[key]["actual"]) for key in date_keys[date])
         for date in date_order]
    ], dtype=np.float64)

    sample_count = float(day_counts.sum())
    observed_rmse_diff = float(
        np.sqrt(left_squared.sum() / sample_count)
        - np.sqrt(right_squared.sum() / sample_count)
    )
    observed_mae_diff = float((left_abs.sum() - right_abs.sum()) / sample_count)

    # Resampled date multiplicities make each complete day the unit of inference.
    multiplicities = np.zeros((len(block_samples), len(date_order)), dtype=np.float64)
    for replicate_index, sampled_indices in enumerate(block_samples):
        multiplicities[replicate_index] = np.bincount(
            sampled_indices, minlength=len(date_order)
        )
    n_resampled = multiplicities @ day_counts
    left_rmse = np.sqrt((multiplicities @ left_squared[0]) / n_resampled)
    right_rmse = np.sqrt((multiplicities @ right_squared[0]) / n_resampled)
    rmse_diffs = left_rmse - right_rmse
    left_mae = (multiplicities @ left_abs[0]) / n_resampled
    right_mae = (multiplicities @ right_abs[0]) / n_resampled
    mae_diffs = left_mae - right_mae

    def centered_two_sided_p(distribution: np.ndarray, observed: float) -> float:
        null_distribution = distribution - observed
        return float(
            (1 + np.count_nonzero(np.abs(null_distribution) >= abs(observed)))
            / (len(distribution) + 1)
        )

    return {
        "comparison_family": label,
        "model": left_name,
        "reference": right_name,
        "day_count": len(date_order),
        "block_days": BLOCK_DAYS,
        "rmse_difference_model_minus_reference": observed_rmse_diff,
        "rmse_difference_ci95_low": float(np.quantile(rmse_diffs, 0.025)),
        "rmse_difference_ci95_high": float(np.quantile(rmse_diffs, 0.975)),
        "rmse_raw_two_sided_p": centered_two_sided_p(rmse_diffs, observed_rmse_diff),
        "mae_difference_model_minus_reference": observed_mae_diff,
        "mae_difference_ci95_low": float(np.quantile(mae_diffs, 0.025)),
        "mae_difference_ci95_high": float(np.quantile(mae_diffs, 0.975)),
        "mae_raw_two_sided_p": centered_two_sided_p(mae_diffs, observed_mae_diff),
        "bootstrap_replicates": len(block_samples),
    }


def prepare_block_samples(day_count: int) -> np.ndarray:
    if day_count < BLOCK_DAYS:
        raise ValueError("Not enough complete dates for the configured block length.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    blocks_per_replicate = int(np.ceil(day_count / BLOCK_DAYS))
    starts = rng.integers(0, day_count - BLOCK_DAYS + 1,
                          size=(BOOTSTRAP_REPLICATES, blocks_per_replicate))
    samples = np.empty((BOOTSTRAP_REPLICATES, day_count), dtype=np.int32)
    for replicate, block_starts in enumerate(starts):
        indices = np.concatenate([
            np.arange(start, start + BLOCK_DAYS, dtype=np.int32)
            for start in block_starts
        ])
        samples[replicate] = indices[:day_count]
    return samples


def compute_directional_baselines(
    predictions: dict[str, dict[tuple, dict]],
    dataset_path: Path,
) -> tuple[list[dict], dict[str, float]]:
    cache = np.load(dataset_path, allow_pickle=False)
    x = cache["X"]
    origins = cache["origin_timestamp"]
    targets = cache["target_timestamp"]
    base_closes = cache["base_close"]
    previous_close_by_target = {}
    for index, target in enumerate(targets):
        origin = str(origins[index])
        close_t = float(base_closes[index])
        previous_close = close_t * (1.0 + float(x[index, -2, 3]))
        previous_close_by_target[str(target)] = (origin, close_t, previous_close)

    naive = predictions["naive_close"]
    keys = sorted(naive)
    if any(key[2] not in previous_close_by_target for key in keys):
        raise ValueError("A validation target is missing from the frozen primary dataset.")
    results = []
    latest_change_by_target = {
        key[2]: row["base"] - previous_close_by_target[key[2]][2]
        for key, row in naive.items()
    }
    for fold in range(1, 6):
        fold_keys = [key for key in keys if naive[key]["fold"] == fold]
        scopes = [("fold", fold, fold_keys)]
        if fold == 5:
            scopes.append(("pooled", "", keys))
        for scope, scope_fold, scoped_keys in scopes:
            changed = 0
            following_correct = 0
            opposite_correct = 0
            for key in scoped_keys:
                row = naive[key]
                if row["actual"] == row["base"]:
                    continue
                origin, cached_base, previous = previous_close_by_target[key[2]]
                if cached_base != row["base"]:
                    raise ValueError(f"Cached input/base close mismatch for {key}")
                origin_date = origin[:10]
                if origin_date >= CUTOFF:
                    raise ValueError(f"Origin at/after sealed cutoff: {key}")
                latest_change = row["base"] - previous
                actual_up = row["actual"] > row["base"]
                following_up = latest_change > 0
                opposite_up = latest_change < 0
                following_correct += following_up == actual_up
                opposite_correct += opposite_up == actual_up
                changed += 1
            results.extend([
                {
                    "scope": scope, "fold": scope_fold,
                    "directional_baseline": "follow_latest_change",
                    "changed_target_rows": changed,
                    "accuracy": following_correct / changed,
                },
                {
                    "scope": scope, "fold": scope_fold,
                    "directional_baseline": "oppose_latest_change",
                    "changed_target_rows": changed,
                    "accuracy": opposite_correct / changed,
                },
            ])
    return results, latest_change_by_target


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_DIR}")
    predictions = read_all_predictions()
    selected_classic = load_inner_selected_classic()
    groups = make_group_selected(predictions, selected_classic)
    directions, latest_change_by_target = compute_directional_baselines(
        predictions, RUN_DIR / "w12_h1_ohlc.npz"
    )

    fold_table = []
    for model in (*PRIMARY_MODELS, "classic_best_inner"):
        rows = groups[model] if model in groups else predictions[model]
        for fold in range(1, 6):
            fold_table.append(metric_row(
                model, fold, rows, predictions["naive_close"],
                predictions["moving_average_3"], latest_change_by_target,
            ))
        fold_table.append(metric_row(
            model, None, rows, predictions["naive_close"],
            predictions["moving_average_3"], latest_change_by_target,
        ))

    all_dates = sorted({row["date"] for row in predictions["naive_close"].values()})
    date_keys = {
        date: sorted(key for key, row in predictions["naive_close"].items()
                     if row["date"] == date)
        for date in all_dates
    }
    block_samples = prepare_block_samples(len(all_dates))

    contrasts = []
    compared_models = [model for model in PRIMARY_MODELS if model != "naive_close"]
    compared_models.append("classic_best_inner")
    for model in compared_models:
        model_rows = groups[model] if model in groups else predictions[model]
        for reference in ("naive_close", "moving_average_3"):
            if model == reference:
                continue
            contrasts.append(bootstrap_comparison(
                "model_vs_baseline", model, reference, model_rows,
                predictions[reference], all_dates, date_keys, block_samples,
            ))
    model_family = [row for row in contrasts if row["comparison_family"] == "model_vs_baseline"]
    rmse_adjusted = holm_adjust([row["rmse_raw_two_sided_p"] for row in model_family])
    mae_adjusted = holm_adjust([row["mae_raw_two_sided_p"] for row in model_family])
    for row, rmse_p, mae_p in zip(model_family, rmse_adjusted, mae_adjusted):
        row["rmse_holm_adjusted_p"] = rmse_p
        row["mae_holm_adjusted_p"] = mae_p

    group_names = ("classic_best_inner", "ann", "cnn")
    group_contrasts = []
    for index, left_name in enumerate(group_names):
        for right_name in group_names[index + 1:]:
            group_contrasts.append(bootstrap_comparison(
                "selected_group_vs_group", left_name, right_name,
                groups[left_name], groups[right_name], all_dates, date_keys,
                block_samples,
            ))
    group_rmse_adjusted = holm_adjust(
        [row["rmse_raw_two_sided_p"] for row in group_contrasts]
    )
    group_mae_adjusted = holm_adjust(
        [row["mae_raw_two_sided_p"] for row in group_contrasts]
    )
    for row, rmse_p, mae_p in zip(group_contrasts, group_rmse_adjusted,
                                  group_mae_adjusted):
        row["rmse_holm_adjusted_p"] = rmse_p
        row["mae_holm_adjusted_p"] = mae_p
    contrasts.extend(group_contrasts)

    # Fold consistency uses the best-inner classic series, not an outer-fold winner.
    consistency = []
    fold_metrics = {
        (row["model"], int(row["fold"])): row
        for row in fold_table if row["scope"] == "fold"
    }
    for row in model_family:
        model, reference = row["model"], row["reference"]
        win_count = sum(
            fold_metrics[(model, fold)]["rmse"]
            < fold_metrics[(reference, fold)]["rmse"]
            for fold in range(1, 6)
        )
        pooled = next(
            item for item in fold_table
            if item["scope"] == "pooled" and item["model"] == model
        )
        gate = (
            pooled["rmse"] < next(
                item["rmse"] for item in fold_table
                if item["scope"] == "pooled" and item["model"] == reference
            )
            and win_count >= 4
            and row["rmse_holm_adjusted_p"] < 0.05
            and row["rmse_difference_ci95_high"] < 0
        )
        consistency.append({
            "model": model,
            "reference": reference,
            "folds_won": win_count,
            "fold_consistency_pass": win_count >= 4,
            "pooled_rmse_lower": pooled["rmse"] < next(
                item["rmse"] for item in fold_table
                if item["scope"] == "pooled" and item["model"] == reference
            ),
            "holm_and_ci_pass": row["rmse_holm_adjusted_p"] < 0.05
                and row["rmse_difference_ci95_high"] < 0,
            "protocol_superiority_gate_pass": gate,
        })

    OUTPUT_DIR.mkdir()
    write_csv(OUTPUT_DIR / "metrics_by_fold_and_pooled.csv", fold_table)
    write_csv(OUTPUT_DIR / "paired_day_block_bootstrap.csv", contrasts)
    write_csv(OUTPUT_DIR / "superiority_gates.csv", consistency)
    write_csv(OUTPUT_DIR / "directional_baselines.csv", directions)
    (OUTPUT_DIR / "group_selections.json").write_text(
        json.dumps(selected_classic, indent=2), encoding="utf-8"
    )

    pooled = {row["model"]: row for row in fold_table if row["scope"] == "pooled"}
    lines = [
        "# Final primary-track comparison (development only)",
        "",
        f"- Frozen primary track: W=12, h=1, OHLC; cutoff exclusive: {CUTOFF}.",
        "- Used saved outer-fold predictions and inner-validation selection files only; "
        "no model was fit and no post-cutoff row was read.",
        f"- Paired moving day-block bootstrap: {BOOTSTRAP_REPLICATES:,} resamples, "
        f"{BLOCK_DAYS}-date non-circular blocks, seed {BOOTSTRAP_SEED}; price squared "
        "errors for RMSE and paired absolute errors for MAE.",
        "- Pooled metrics are recomputed from all outer OOF rows, not averaged across folds. "
        "RMSE/MAE ratios below 1 indicate lower error than the reference.",
        "- Holm adjustment is applied separately to RMSE and MAE tests within the "
        "model-vs-baseline family (19 non-self contrasts including the inner-selected classic "
        "group representative) and selected-group family "
        "(3 contrasts). CI columns are percentile bootstrap 95% intervals; p-values "
        "are Holm-adjusted for multiplicity.",
        "",
        "## Pooled metrics",
        "",
        "| Model | N | MAE | RMSE | MAE/naive | RMSE/naive | MAE/MA3 | RMSE/MA3 | Changed-dir. acc. | Δ vs oppose-last (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in (*PRIMARY_MODELS, "classic_best_inner"):
        row = pooled[model]
        lines.append(
            f"| {model} | {row['samples']} | {row['mae']:.6f} | {row['rmse']:.6f} | "
            f"{row['mae_ratio_to_naive']:.4f} | {row['rmse_ratio_to_naive']:.4f} | "
            f"{row['mae_ratio_to_ma3']:.4f} | {row['rmse_ratio_to_ma3']:.4f} | "
            f"{row['changed_direction_accuracy']:.4f} | "
            f"{row['changed_direction_accuracy_minus_opposite_latest_pp']:.2f} |"
        )
    lines.extend([
        "",
        "The per-fold version of the requested table is in "
        "`metrics_by_fold_and_pooled.csv`.",
        "That table also includes changed-row directional accuracy and its "
        "percentage-point difference versus the oppose-latest-change baseline.",
        "",
        "## Superiority gate vs naive",
        "",
        "| Model | Pooled RMSE diff | 95% CI | Holm p | Fold wins | Gate |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for row in model_family:
        if row["reference"] != "naive_close":
            continue
        gate = next(item for item in consistency
                    if item["model"] == row["model"]
                    and item["reference"] == "naive_close")
        lines.append(
            f"| {row['model']} | {row['rmse_difference_model_minus_reference']:.6f} | "
            f"[{row['rmse_difference_ci95_low']:.6f}, "
            f"{row['rmse_difference_ci95_high']:.6f}] | "
            f"{row['rmse_holm_adjusted_p']:.4g} | {gate['folds_won']}/5 | "
            f"{'PASS' if gate['protocol_superiority_gate_pass'] else 'not established'} |"
        )
    lines.extend([
        "",
        "## Paired RMSE and MAE uncertainty",
        "",
        "| Model | Reference | RMSE diff [95% CI] | Holm p | MAE diff [95% CI] | Holm p |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in model_family:
        lines.append(
            f"| {row['model']} | {row['reference']} | "
            f"{row['rmse_difference_model_minus_reference']:.6f} "
            f"[{row['rmse_difference_ci95_low']:.6f}, "
            f"{row['rmse_difference_ci95_high']:.6f}] | "
            f"{row['rmse_holm_adjusted_p']:.4g} | "
            f"{row['mae_difference_model_minus_reference']:.6f} "
            f"[{row['mae_difference_ci95_low']:.6f}, "
            f"{row['mae_difference_ci95_high']:.6f}] | "
            f"{row['mae_holm_adjusted_p']:.4g} |"
        )
    lines.extend([
        "",
        "## Direction-only baselines on changed-target rows",
        "",
        "Follow-latest predicts up only when the latest observed input-bar change was "
        "positive; oppose-latest predicts up only when it was negative. A zero latest "
        "change is non-up for both. Actual unchanged targets are excluded.",
        "",
        "| Scope | Fold | Baseline | Changed rows | Accuracy |",
        "|---|---:|---|---:|---:|",
    ])
    for row in directions:
        lines.append(
            f"| {row['scope']} | {row['fold']} | {row['directional_baseline']} | "
            f"{row['changed_target_rows']} | {row['accuracy']:.4f} |"
        )
    lines.extend([
        "",
            "Model changed-row direction accuracy minus the oppose-latest-change "
            "baseline (percentage points) appears in `metrics_by_fold_and_pooled.csv`.",
            "",
            "## Group comparison and decision",
        "",
        "Classic ML's per-fold representative is chosen by lowest mean inner-fold RMSE "
        "from `inner_selections.csv`; ANN and CNN use the already inner-selected "
        "configurations and five-seed mean predictions. Outer-fold predictions are "
        "used only for paired comparison.",
        "",
        "| Group pair | RMSE diff [95% CI] | Holm p | MAE diff [95% CI] | Holm p |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in group_contrasts:
        lines.append(
            f"| {row['model']} - {row['reference']} | "
            f"{row['rmse_difference_model_minus_reference']:.6f} "
            f"[{row['rmse_difference_ci95_low']:.6f}, "
            f"{row['rmse_difference_ci95_high']:.6f}] | "
            f"{row['rmse_holm_adjusted_p']:.4g} | "
            f"{row['mae_difference_model_minus_reference']:.6f} "
            f"[{row['mae_difference_ci95_low']:.6f}, "
            f"{row['mae_difference_ci95_high']:.6f}] | "
            f"{row['mae_holm_adjusted_p']:.4g} |"
        )
    group_gate_results = {
        item["model"]: item["protocol_superiority_gate_pass"]
        for item in consistency
        if item["reference"] == "naive_close"
        and item["model"] in group_names
    }
    undominated_groups = [
        group for group in group_names
        if group_gate_results[group]
        and not any(
            row["reference"] == group
            and row["rmse_holm_adjusted_p"] < 0.05
            and row["rmse_difference_ci95_high"] < 0
            for row in group_contrasts
        )
    ]
    lines.extend([
        "",
        ("No group passed all predeclared RMSE superiority gates against naive; "
         "retain naive as the default." if not any(group_gate_results.values()) else
         "Groups passing the predeclared RMSE superiority gate against naive: "
         + ", ".join(group for group in group_names if group_gate_results[group]) + "."),
        ("No unique best group is established: " + ", ".join(undominated_groups)
         + " are not statistically separated from every other passing group."
         if len(undominated_groups) > 1 else
         ("Best group under the pairwise bootstrap comparisons: " + undominated_groups[0] + "."
          if undominated_groups else
          "Pairwise results do not establish a unique leading group.")),
        "RMSE is the protocol's primary decision metric; the generally higher model "
        "MAE relative to naive remains an important trade-off, consistent with the "
        "unchanged-close frequency.",
        "This is a development-only result. No model freeze or sealed-test evaluation "
        "was performed.",
        "",
    ])
    (OUTPUT_DIR / "FINAL_COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote final comparison artifacts to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
