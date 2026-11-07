"""Run one predeclared ablation track with the frozen nested-CV protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import run_classic_ml as classic
import run_neural as neural
from build_dataset import make_outer_folds
from run_baselines import (
    calculate_metrics,
    moving_average_3_price,
    read_fold_mase_scale,
)


TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
SOURCE = Path(__file__).resolve().parents[3] / "data" / "KBANK_5m.csv"
SNAPSHOT = RUN_DIR / "KBANK_5m_pre_cutoff.csv"
CUTOFF = "2026-10-21"
TRACKS = {
    "w24_h1_ohlc": (24, 1, "ohlc"),
    "w12_h1_ohlcv": (12, 1, "ohlcv"),
    "w12_h3_ohlc": (12, 3, "ohlc"),
}
SEEDS = (0, 1, 2, 3, 4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_numeric_rows(path: Path, integer_fields: set[str]) -> list[dict]:
    rows = load_csv(path)
    converted = []
    for row in rows:
        converted_row = {}
        for key, value in row.items():
            if key in {"model", "selected_config"}:
                converted_row[key] = value
            elif value == "":
                converted_row[key] = value
            elif key in integer_fields:
                converted_row[key] = int(value)
            else:
                try:
                    converted_row[key] = float(value)
                except ValueError:
                    converted_row[key] = value
        converted.append(converted_row)
    return converted


def validate_baseline_artifacts(
    directory: Path, expected: tuple[tuple[int, int], ...]
) -> tuple[list[dict], list[dict]]:
    metrics_path = directory / "fold_metrics.csv"
    predictions_path = directory / "outer_predictions.csv"
    if not metrics_path.is_file() or not predictions_path.is_file():
        raise FileExistsError(
            "Baseline output is incomplete; refusing to overwrite its partial artifacts."
        )
    metrics = load_numeric_rows(metrics_path, {"fold", "train_samples", "validation_samples"})
    predictions = load_numeric_rows(predictions_path, {"fold"})
    expected_models = {"naive_close", "drift", "moving_average_3"}
    for fold, counts in enumerate(expected, start=1):
        fold_metrics = [row for row in metrics if row["fold"] == fold]
        if {row["model"] for row in fold_metrics} != expected_models:
            raise ValueError(f"Existing baseline metrics do not validate for fold {fold}.")
        if any(row["validation_samples"] != counts[1] for row in fold_metrics):
            raise ValueError(f"Existing baseline validation count differs in fold {fold}.")
        fold_predictions = [row for row in predictions if row["fold"] == fold]
        if {row["model"] for row in fold_predictions} != expected_models:
            raise ValueError(f"Existing baseline predictions do not validate for fold {fold}.")
        if any(row["target_date"] >= CUTOFF for row in fold_predictions):
            raise ValueError("Existing baseline predictions include sealed-test dates.")
        expected_prediction_count = counts[1] * len(expected_models)
        if len(fold_predictions) != expected_prediction_count:
            raise ValueError(f"Existing baseline prediction count differs in fold {fold}.")
    return metrics, predictions


def validate_classic_artifacts(
    directory: Path, expected: tuple[tuple[int, int], ...]
) -> tuple[list[dict], list[dict], list[dict]]:
    paths = (
        directory / "fold_metrics.csv",
        directory / "inner_selections.csv",
        directory / "outer_predictions.csv",
    )
    if not all(path.is_file() for path in paths):
        raise FileExistsError(
            "Classic ML output is incomplete; refusing to overwrite its partial artifacts."
        )
    metrics = load_numeric_rows(
        paths[0], {"fold", "train_samples", "validation_samples", "selected_config_index"}
    )
    selections = load_csv(paths[1])
    predictions = load_numeric_rows(paths[2], {"fold"})
    expected_models = set(classic.CONFIGS)
    for fold, counts in enumerate(expected, start=1):
        fold_metrics = [row for row in metrics if row["fold"] == fold]
        fold_selections = [row for row in selections if int(row["outer_fold"]) == fold]
        fold_predictions = [row for row in predictions if row["fold"] == fold]
        if {row["model"] for row in fold_metrics} != expected_models:
            raise ValueError(f"Existing classic metrics do not validate for fold {fold}.")
        if {row["model"] for row in fold_selections} != expected_models:
            raise ValueError(f"Existing classic selections do not validate for fold {fold}.")
        if any(row["validation_samples"] != counts[1] for row in fold_metrics):
            raise ValueError(f"Existing classic validation count differs in fold {fold}.")
        if any(row["target_date"] >= CUTOFF for row in fold_predictions):
            raise ValueError("Existing classic predictions include sealed-test dates.")
        expected_count = counts[1] * sum(
            len(classic.seed_list(model)) + 1 for model in expected_models
        )
        if len(fold_predictions) != expected_count:
            raise ValueError(f"Existing classic prediction count differs in fold {fold}.")
    return metrics, selections, predictions


def validate_neural_artifacts(
    directory: Path, family: str, expected: tuple[tuple[int, int], ...]
) -> tuple[list[dict], list[dict], list[dict]]:
    paths = (
        directory / f"{family}_fold_metrics.csv",
        directory / f"{family}_inner_selections.csv",
        directory / f"{family}_outer_predictions.csv",
    )
    if not all(path.is_file() for path in paths):
        raise FileExistsError(
            f"{family} output is incomplete; refusing to overwrite partial artifacts."
        )
    metrics = load_numeric_rows(paths[0], {"fold", "train_samples", "validation_samples"})
    selections = load_csv(paths[1])
    predictions = load_numeric_rows(paths[2], {"fold"})
    if len(metrics) != 5 or {int(row["outer_fold"]) for row in selections} != {1, 2, 3, 4, 5}:
        raise ValueError(f"Existing {family} metrics/selections are incomplete.")
    for fold, counts in enumerate(expected, start=1):
        row = next(item for item in metrics if item["fold"] == fold)
        if row["validation_samples"] != counts[1]:
            raise ValueError(f"Existing {family} validation count differs in fold {fold}.")
        fold_predictions = [item for item in predictions if item["fold"] == fold]
        if any(item["target_date"] >= CUTOFF for item in fold_predictions):
            raise ValueError(f"Existing {family} predictions include sealed-test dates.")
        if len(fold_predictions) != counts[1] * (len(SEEDS) + 1):
            raise ValueError(f"Existing {family} prediction count differs in fold {fold}.")
    return metrics, selections, predictions


def fold_expectations(track: str) -> tuple[tuple[int, int], ...]:
    path = RUN_DIR / "fold_counts.csv"
    expected = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["track"] == track:
                expected[int(row["fold"])] = (
                    int(row["train_samples"]),
                    int(row["validation_samples"]),
                )
    if set(expected) != {1, 2, 3, 4, 5}:
        raise ValueError(f"Frozen fold counts are missing for {track}.")
    return tuple(expected[index] for index in range(1, 6))


def load_track(path: Path, track: str) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key].copy() for key in archive.files}
    if result["X"].ndim != 3 or result["X"].shape[2] != len(result["channels"]):
        raise ValueError(f"Unexpected feature array shape in {track}.")
    if np.any(result["target_date"] >= CUTOFF):
        raise ValueError(f"{track} contains a label at or after the cutoff.")
    if not np.allclose(
        result["base_close"] * np.exp(result["y_log_return"]),
        result["target_close"],
        rtol=1e-10,
        atol=1e-9,
    ):
        raise ValueError(f"{track} target does not invert to close prices.")
    return result


def build_baselines(data: dict, folds: list[dict], expected: tuple) -> tuple[list[dict], list[dict]]:
    x = data["X"]
    y = data["y_log_return"]
    base = data["base_close"]
    target = data["target_close"]
    dates = data["target_date"]
    timestamps = data["target_timestamp"]
    close_channel = list(data["channels"]).index("close")
    metrics_rows = []
    predictions = []
    for outer, expected_counts in zip(folds, expected):
        train = np.isin(dates, outer["train_dates"])
        validation = np.isin(dates, outer["validation_dates"])
        embargo = np.isin(dates, outer["embargo_dates"])
        counts = (int(train.sum()), int(validation.sum()))
        if counts != expected_counts:
            raise ValueError(f"Outer fold {outer['fold']} counts changed: {counts}")
        if np.any((train | validation) & embargo) or np.any(train & validation):
            raise ValueError(f"Outer fold {outer['fold']} violates embargo.")
        if np.any(dates[validation] >= CUTOFF):
            raise ValueError("Validation reached the sealed-test cutoff.")

        validation_base = base[validation]
        validation_target = target[validation]
        mase_scale = read_fold_mase_scale(set(outer["train_dates"]))
        mean_return = float(np.mean(y[train]))
        forecasts = {
            "naive_close": validation_base.copy(),
            "drift": validation_base * np.exp(mean_return),
            "moving_average_3": moving_average_3_price(
                x[validation], validation_base, close_channel
            ),
        }
        fold_metrics = {}
        validation_indices = np.flatnonzero(validation)
        for model, forecast in forecasts.items():
            metrics = calculate_metrics(
                validation_target, forecast, validation_base, mase_scale
            )
            fold_metrics[model] = metrics
            metrics_rows.append({
                "fold": outer["fold"],
                "model": model,
                "train_samples": counts[0],
                "validation_samples": counts[1],
                **metrics,
            })
            for local_index, sample_index in enumerate(validation_indices):
                predictions.append({
                    "fold": outer["fold"],
                    "model": model,
                    "target_date": dates[sample_index],
                    "target_timestamp": timestamps[sample_index],
                    "base_close": validation_base[local_index],
                    "actual_close": validation_target[local_index],
                    "predicted_close": forecast[local_index],
                })
        naive_metrics = fold_metrics["naive_close"]
        for row in metrics_rows[-len(forecasts):]:
            for metric in ("mae", "rmse", "mape", "mase"):
                row[f"{metric}_ratio_to_naive"] = row[metric] / naive_metrics[metric]
    return metrics_rows, predictions


def build_classic(
    data: dict,
    folds: list[dict],
    expected: tuple,
    baseline_metrics: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    x = data["X"].reshape(len(data["X"]), -1).astype(np.float64)
    y = data["y_log_return"]
    base = data["base_close"]
    target = data["target_close"]
    dates = data["target_date"]
    timestamps = data["target_timestamp"]
    baseline_by_fold = {
        (row["fold"], row["model"]): row for row in baseline_metrics
    }
    metrics_rows = []
    selections = []
    predictions = []
    for outer, expected_counts in zip(folds, expected):
        train = np.isin(dates, outer["train_dates"])
        validation = np.isin(dates, outer["validation_dates"])
        embargo = np.isin(dates, outer["embargo_dates"])
        counts = (int(train.sum()), int(validation.sum()))
        if counts != expected_counts or np.any((train | validation) & embargo):
            raise ValueError(f"Classic outer fold {outer['fold']} partition changed.")
        validation_base = base[validation]
        validation_target = target[validation]
        mase_scale = read_fold_mase_scale(set(outer["train_dates"]))
        for model in classic.CONFIGS:
            selected, config_scores = classic.select_config(
                model, x, y, base, target, dates, outer["train_dates"]
            )
            selections.append({
                "outer_fold": outer["fold"],
                "model": model,
                "selected_config_index": selected["config_index"],
                "selected_config": json.dumps(selected["config"], sort_keys=True),
                "mean_inner_rmse": selected["mean_inner_rmse"],
                "all_config_scores": json.dumps(config_scores, sort_keys=True),
            })
            seed_returns = classic.predictions_for_config(
                model, selected["config"], x[train], y[train], x[validation]
            )
            seed_closes = {
                seed: validation_base * np.exp(predicted_return)
                for seed, predicted_return in seed_returns.items()
            }
            mean_close = np.mean(np.stack(list(seed_closes.values())), axis=0)
            metrics = calculate_metrics(
                validation_target, mean_close, validation_base, mase_scale
            )
            naive_rmse = baseline_by_fold[(outer["fold"], "naive_close")]["rmse"]
            naive_mae = baseline_by_fold[(outer["fold"], "naive_close")]["mae"]
            ma3_rmse = baseline_by_fold[(outer["fold"], "moving_average_3")]["rmse"]
            per_seed_metrics = [
                calculate_metrics(
                    validation_target, forecast, validation_base, mase_scale
                )
                for forecast in seed_closes.values()
            ]
            metrics_rows.append({
                "fold": outer["fold"],
                "model": model,
                "selected_config_index": selected["config_index"],
                "selected_config": json.dumps(selected["config"], sort_keys=True),
                "train_samples": counts[0],
                "validation_samples": counts[1],
                **metrics,
                "mae_ratio_to_naive": metrics["mae"] / naive_mae,
                "rmse_ratio_to_naive": metrics["rmse"] / naive_rmse,
                "rmse_ratio_to_moving_average_3": metrics["rmse"] / ma3_rmse,
                **{
                    f"seed_{metric}_mean": float(np.mean([item[metric] for item in per_seed_metrics]))
                    for metric in ("mae", "rmse", "mape", "mase")
                },
                **{
                    f"seed_{metric}_std": float(np.std(
                        [item[metric] for item in per_seed_metrics], ddof=1
                    )) if len(per_seed_metrics) > 1 else 0.0
                    for metric in ("mae", "rmse", "mape", "mase")
                },
            })
            for seed, forecast in seed_closes.items():
                for local_index, sample_index in enumerate(np.flatnonzero(validation)):
                    predictions.append({
                        "fold": outer["fold"],
                        "model": model,
                        "seed": seed,
                        "target_date": dates[sample_index],
                        "target_timestamp": timestamps[sample_index],
                        "base_close": validation_base[local_index],
                        "actual_close": validation_target[local_index],
                        "predicted_close": forecast[local_index],
                    })
            for local_index, sample_index in enumerate(np.flatnonzero(validation)):
                predictions.append({
                    "fold": outer["fold"],
                    "model": model,
                    "seed": "mean",
                    "target_date": dates[sample_index],
                    "target_timestamp": timestamps[sample_index],
                    "base_close": validation_base[local_index],
                    "actual_close": validation_target[local_index],
                    "predicted_close": mean_close[local_index],
                })
        print(f"classic outer_fold={outer['fold']}/5 completed", flush=True)
    return metrics_rows, selections, predictions


def write_report(track: str, output: Path, baseline: list[dict],
                 classic_rows: list[dict], neural_rows: dict[str, list[dict]]) -> None:
    rows = baseline + classic_rows + [
        row for family_rows in neural_rows.values() for row in family_rows
    ]
    lines = [
        f"# Ablation results: {track}",
        "",
        f"- Development-only track, cutoff exclusive `{CUTOFF}`.",
        "- Same five outer folds, one-date embargo, three inner folds, six configs "
        "per fitted model, fixed seeds, and RMSE selection rule as the primary run.",
        "- No test rows were parsed; no model selection used outer validation.",
        "",
        "| Fold | Model | MAE | RMSE | MAE/naive | RMSE/naive |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if "mae_ratio_to_naive" not in row:
            naive = next(
                baseline_row for baseline_row in baseline
                if baseline_row["fold"] == row["fold"]
                and baseline_row["model"] == "naive_close"
            )
            row["mae_ratio_to_naive"] = row["mae"] / naive["mae"]
        if "rmse_ratio_to_naive" not in row:
            naive = next(
                baseline_row for baseline_row in baseline
                if baseline_row["fold"] == row["fold"]
                and baseline_row["model"] == "naive_close"
            )
            row["rmse_ratio_to_naive"] = row["rmse"] / naive["rmse"]
        lines.append(
            f"| {row['fold']} | {row['model']} | {row['mae']:.6f} | "
            f"{row['rmse']:.6f} | {row['mae_ratio_to_naive']:.4f} | "
            f"{row['rmse_ratio_to_naive']:.4f} |"
        )
    lines.extend(["", "Results are descriptive ablation results; no model freeze or test evaluation was performed.", ""])
    (output / "ABLATION_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing incomplete track after validating completed stage artifacts.",
    )
    args = parser.parse_args()
    track = args.track
    window, horizon, feature_set = TRACKS[track]
    dataset_path = RUN_DIR / f"{track}.npz"
    output = RUN_DIR / "ablations" / track
    if output.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite ablation output: {output}")
    if not dataset_path.is_file() or not SNAPSHOT.is_file():
        raise FileNotFoundError(f"Missing frozen dataset or snapshot for {track}.")

    source_hash = sha256_file(SOURCE)
    source_provenance = json.loads(
        (RUN_DIR / "provenance.json").read_text(encoding="utf-8")
    )
    if source_hash != source_provenance["source"]["source_sha256_full_file"]:
        raise ValueError("Source data hash differs from the frozen development run.")
    data = load_track(dataset_path, track)
    expected = fold_expectations(track)
    folds = make_outer_folds(sorted(set(data["target_date"].tolist())))
    if len(folds) != 5:
        raise ValueError("Expected five predeclared outer folds.")

    if output.exists():
        provenance_path = output / "provenance.json"
        if not provenance_path.is_file():
            raise ValueError("Existing ablation directory lacks provenance; refusing resume.")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance.get("status") != "started" or provenance.get("track") != track:
            raise ValueError("Only a matching, incomplete ablation can be resumed.")
        if provenance.get("dataset_sha256") != sha256_file(dataset_path):
            raise ValueError("Existing ablation dataset hash differs; refusing resume.")
        if provenance.get("source_sha256") != source_hash:
            raise ValueError("Existing ablation source hash differs; refusing resume.")
        provenance["resume_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=TASK_DIR.parents[1], text=True
        ).strip()
        provenance["resume_runner_sha256"] = sha256_file(Path(__file__))
        provenance["protocol_sha256_at_start"] = provenance.get("protocol_sha256")
        provenance["protocol_sha256"] = sha256_file(
            Path(__file__).with_name("PROTOCOL.md")
        )
    else:
        output.mkdir(parents=True, exist_ok=False)
        provenance = None
    baseline_dir = output / "baseline"
    classic_dir = output / "classic_ml"
    neural_dir = output / "neural"
    for path in (baseline_dir, classic_dir, neural_dir):
        path.mkdir(exist_ok=True)
    config = {
        "track": track,
        "window": window,
        "horizon": horizon,
        "feature_set": feature_set,
        "outer_folds": 5,
        "inner_folds": 3,
        "embargo_dates": 1,
        "classic_configs_per_model": 6,
        "neural_configs_per_family": 6,
        "seeds": SEEDS,
        "cutoff_exclusive": CUTOFF,
    }
    initial_provenance = {
        "status": "started",
        "track": track,
        "config": config,
        "source_sha256": source_hash,
        "source_rows_before_cutoff": source_provenance["source_rows_before_cutoff_including_exact_duplicates"],
        "source_file_will_not_be_modified": True,
        "source_sha256_after_run": None,
        "protocol_sha256": sha256_file(Path(__file__).with_name("PROTOCOL.md")),
        "dataset_sha256": sha256_file(dataset_path),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=TASK_DIR.parents[1], text=True
        ).strip(),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "test_labels_or_metrics_read": False,
    }
    if provenance is None:
        provenance = initial_provenance
    else:
        comparable_config = json.loads(json.dumps(initial_provenance["config"]))
        for key, expected_value in (
            ("config", comparable_config),
            ("dataset_sha256", initial_provenance["dataset_sha256"]),
        ):
            if provenance.get(key) != expected_value:
                raise ValueError(f"Existing provenance field {key!r} does not match.")

    provenance_path = output / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if (baseline_dir / "fold_metrics.csv").exists() or (baseline_dir / "outer_predictions.csv").exists():
        baseline_metrics, baseline_predictions = validate_baseline_artifacts(
            baseline_dir, expected
        )
    else:
        baseline_metrics, baseline_predictions = build_baselines(data, folds, expected)
        write_csv(baseline_dir / "fold_metrics.csv", baseline_metrics)
        write_csv(baseline_dir / "outer_predictions.csv", baseline_predictions)

    classic_paths = (
        classic_dir / "fold_metrics.csv",
        classic_dir / "inner_selections.csv",
        classic_dir / "outer_predictions.csv",
    )
    if any(path.exists() for path in classic_paths):
        if not all(path.exists() for path in classic_paths):
            raise FileExistsError("Classic ML output is partial; manual review is required.")
        classic_metrics, classic_selections, classic_predictions = validate_classic_artifacts(
            classic_dir, expected
        )
    else:
        classic_metrics, classic_selections, classic_predictions = build_classic(
            data, folds, expected, baseline_metrics
        )
        write_csv(classic_dir / "fold_metrics.csv", classic_metrics)
        write_csv(classic_dir / "inner_selections.csv", classic_selections)
        write_csv(classic_dir / "outer_predictions.csv", classic_predictions)

    baseline_by_fold = {
        (int(row["fold"]), row["model"]): row for row in baseline_metrics
    }
    ma3_predictions = {}
    for row in baseline_predictions:
        if row["model"] == "moving_average_3":
            ma3_predictions[
                (int(row["fold"]), row["target_date"], row["target_timestamp"])
            ] = float(row["predicted_close"])
    neural.EXPECTED_FOLD_COUNTS = expected
    neural_rows = {}
    for family in ("ann", "cnn"):
        family_paths = (
            neural_dir / f"{family}_fold_metrics.csv",
            neural_dir / f"{family}_inner_selections.csv",
            neural_dir / f"{family}_outer_predictions.csv",
        )
        if any(path.exists() for path in family_paths):
            if not all(path.exists() for path in family_paths):
                raise FileExistsError(f"{family} output is partial; manual review is required.")
            family_metrics, selections, predictions = validate_neural_artifacts(
                neural_dir, family, expected
            )
            neural_rows[family] = family_metrics
            continue
        family_metrics, selections, predictions = neural.run_family(
            family,
            data["X"].astype(np.float32),
            data["y_log_return"].astype(np.float64),
            data["base_close"].astype(np.float64),
            data["target_close"].astype(np.float64),
            data["target_date"],
            data["target_timestamp"],
            folds,
            baseline_by_fold,
            ma3_predictions,
            {},
        )
        neural_rows[family] = family_metrics
        write_csv(neural_dir / f"{family}_fold_metrics.csv", family_metrics)
        write_csv(neural_dir / f"{family}_inner_selections.csv", selections)
        write_csv(neural_dir / f"{family}_outer_predictions.csv", predictions)
        print(f"{family} complete for {track}", flush=True)

    write_report(track, output, baseline_metrics, classic_metrics, neural_rows)
    final_source_hash = sha256_file(SOURCE)
    if final_source_hash != source_hash:
        raise RuntimeError("Source data changed during ablation training.")
    provenance.update({
        "status": "completed",
        "source_sha256_after_run": final_source_hash,
        "source_unchanged_during_run": True,
        "test_labels_or_metrics_read": False,
        "result_files_sha256": {
            str(path.relative_to(output)): sha256_file(path)
            for path in output.rglob("*")
            if path.is_file() and path.name != "provenance.json"
        },
    })
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Completed ablation track {track}: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
