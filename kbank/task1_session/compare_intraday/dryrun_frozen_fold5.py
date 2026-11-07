"""Dry-run the sealed-test frozen models using development fold 5 only."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from build_dataset import make_outer_folds
from run_baselines import calculate_metrics, moving_average_3_price, read_fold_mase_scale
from run_classic_ml import new_model
from run_neural import fit_fixed_epochs


ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
COMPARE_DIR = Path(__file__).resolve().parent
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
DATASET = RUN_DIR / "w12_h1_ohlc.npz"
MANIFEST = COMPARE_DIR / "sealed_test_primary_w12_h1.json"
OUTPUT_DIR = RUN_DIR / "dryrun_fold5_v2"
BASELINE_METRICS = RUN_DIR / "baseline_v1" / "fold_metrics.csv"
CLASSIC_METRICS = RUN_DIR / "classic_ml_v1" / "fold_metrics.csv"
ANN_METRICS = RUN_DIR / "neural_v1" / "ann_fold_metrics.csv"
CNN_METRICS = RUN_DIR / "neural_v1" / "cnn_fold_metrics.csv"
SEED_PREDICTIONS = {
    "ann": RUN_DIR / "neural_v1" / "ann_outer_predictions.csv",
    "cnn": RUN_DIR / "neural_v1" / "cnn_outer_predictions.csv",
}
CUTOFF = "2026-10-21"
SEEDS = (0, 1, 2, 3, 4)
DETERMINISTIC_RELATIVE_TOLERANCE = 1e-6
NEURAL_ABSOLUTE_FLOOR = 1e-8
REQUIREMENTS = TASK_DIR / "requirements-training.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty output: {path}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stored_metric(path: Path, model: str, fold: int = 5) -> dict[str, float]:
    matches = [
        row for row in read_csv(path)
        if int(row["fold"]) == fold and row.get("model") == model
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one stored metric row for {model} fold {fold}.")
    return {key: float(matches[0][key]) for key in (
        "mae", "rmse", "seed_mae_mean", "seed_mae_std", "seed_rmse_mean", "seed_rmse_std"
    ) if key in matches[0] and matches[0][key] != ""}


def reference_seed_metrics(
    model: str, actual: np.ndarray
) -> list[dict[str, float]]:
    rows = [
        row for row in read_csv(SEED_PREDICTIONS[model])
        if int(row["fold"]) == 5 and row["model"] == model and row["seed"] != "mean"
    ]
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["seed"], []).append(row)
    if set(grouped) != {str(seed) for seed in SEEDS}:
        raise ValueError(f"Expected stored predictions for five {model.upper()} seeds.")
    if any(len(grouped[str(seed)]) != len(actual) for seed in SEEDS):
        raise ValueError(f"Stored {model.upper()} seed predictions have the wrong row count.")
    results = []
    for seed in SEEDS:
        ordered = sorted(grouped[str(seed)], key=lambda row: row["target_timestamp"])
        predicted = np.asarray([float(row["predicted_close"]) for row in ordered])
        results.append({
            "seed": seed,
            "mae": float(np.mean(np.abs(predicted - actual))),
            "rmse": float(np.sqrt(np.mean(np.square(predicted - actual)))),
        })
    return results


def compare_metric(
    model: str, metric: str, value: float, reference: dict[str, float]
) -> dict:
    difference = abs(value - reference[metric])
    if model in {"naive_close", "moving_average_3", "ridge"}:
        allowed = abs(reference[metric]) * DETERMINISTIC_RELATIVE_TOLERANCE
        comparison = "relative_1e-6"
        relative_difference = (
            difference / abs(reference[metric]) if reference[metric] != 0 else difference
        )
        passed = relative_difference <= DETERMINISTIC_RELATIVE_TOLERANCE
    else:
        allowed = max(NEURAL_ABSOLUTE_FLOOR, reference[f"seed_{metric}_std"])
        comparison = "stored_seed_std"
        relative_difference = (
            difference / abs(reference[metric]) if reference[metric] != 0 else difference
        )
        passed = difference <= allowed
    return {
        "dryrun": value,
        "stored": reference[metric],
        "absolute_difference": difference,
        "relative_difference": relative_difference,
        "allowed_difference": allowed,
        "comparison_rule": comparison,
        "passed": passed,
    }


def verify_training_requirements() -> dict[str, str]:
    versions = {}
    with REQUIREMENTS.open("r", encoding="utf-8") as stream:
        for line in stream:
            requirement = line.strip()
            if not requirement or requirement.startswith("#"):
                continue
            package, separator, expected_version = requirement.partition("==")
            if not separator:
                raise ValueError(f"Unpinned package in training requirements: {requirement}")
            actual_version = importlib.metadata.version(package)
            if actual_version != expected_version:
                raise RuntimeError(
                    f"{package} version {actual_version} differs from pinned {expected_version}."
                )
            versions[package] = actual_version
    return versions


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite dry-run output: {OUTPUT_DIR}")
    required = (
        DATASET, MANIFEST, BASELINE_METRICS, CLASSIC_METRICS, ANN_METRICS, CNN_METRICS,
        *SEED_PREDICTIONS.values(),
    )
    if not all(path.is_file() for path in (*required, REQUIREMENTS)):
        raise FileNotFoundError("Required development-only artifacts are missing.")
    package_versions = verify_training_requirements()

    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if frozen["track"] != "w12_h1_ohlc" or frozen["status"] != "frozen_not_run":
        raise ValueError("Unexpected frozen primary-track manifest.")
    frozen_by_name = {row["name"]: row for row in frozen["models"]}
    if set(frozen_by_name) != {"naive_close", "moving_average_3", "ridge", "ann", "cnn"}:
        raise ValueError("Frozen model set differs from the requested dry-run set.")

    torch.set_num_threads(1)
    with np.load(DATASET, allow_pickle=False) as data:
        x = data["X"].astype(np.float32)
        y = data["y_log_return"].astype(np.float64)
        base_close = data["base_close"].astype(np.float64)
        actual = data["target_close"].astype(np.float64)
        target_dates = data["target_date"]
        target_timestamps = data["target_timestamp"]
    if len(x) != 11821 or np.any(target_dates >= CUTOFF):
        raise ValueError("Development-only dataset count/cutoff differs from the approved track.")

    outer = make_outer_folds(sorted(set(target_dates.tolist())))[-1]
    train_mask = np.isin(target_dates, outer["train_dates"])
    validation_mask = np.isin(target_dates, outer["validation_dates"])
    embargo_mask = np.isin(target_dates, outer["embargo_dates"])
    if (int(train_mask.sum()), int(validation_mask.sum())) != (11053, 734):
        raise ValueError("Fold-5 sample counts differ from the frozen protocol.")
    if np.any((train_mask | validation_mask) & embargo_mask):
        raise ValueError("Fold-5 embargo samples leaked into a partition.")
    if np.any(target_dates[validation_mask] >= CUTOFF):
        raise ValueError("Fold-5 validation reaches the sealed-test cutoff.")

    x_train, y_train = x[train_mask], y[train_mask]
    x_validation, y_validation = x[validation_mask], y[validation_mask]
    base_validation, actual_validation = base_close[validation_mask], actual[validation_mask]
    validation_dates = target_dates[validation_mask]
    validation_timestamps = target_timestamps[validation_mask]
    mase_scale = read_fold_mase_scale(set(outer["train_dates"]))

    predictions: dict[str, np.ndarray] = {
        "naive_close": base_validation.copy(),
        "moving_average_3": moving_average_3_price(x_validation, base_validation, 3),
    }

    ridge_config = frozen_by_name["ridge"]["config"]
    ridge = new_model("ridge", ridge_config, seed=0)
    ridge.fit(x_train.reshape(len(x_train), -1).astype(np.float64), y_train)
    ridge_return = np.asarray(
        ridge.predict(x_validation.reshape(len(x_validation), -1).astype(np.float64)),
        dtype=np.float64,
    )
    predictions["ridge"] = base_validation * np.exp(ridge_return)

    seed_predictions: dict[str, list[np.ndarray]] = {}
    for family in ("ann", "cnn"):
        row = frozen_by_name[family]
        config = row["config"]
        epochs = int(row["refit_epochs"])
        seeds = tuple(int(seed) for seed in row["seeds"])
        if seeds != SEEDS:
            raise ValueError(f"Frozen {family.upper()} seeds differ from protocol.")
        seed_predictions[family] = [
            fit_fixed_epochs(
                family,
                config,
                seed,
                epochs,
                x_train,
                y_train,
                x_validation,
                base_validation,
            )
            for seed in seeds
        ]
        predictions[family] = np.mean(np.stack(seed_predictions[family]), axis=0)

    if set(predictions) != set(frozen_by_name):
        raise ValueError("Dry-run did not produce all and only the frozen models.")
    metric_paths = {
        "naive_close": BASELINE_METRICS,
        "moving_average_3": BASELINE_METRICS,
        "ridge": CLASSIC_METRICS,
        "ann": ANN_METRICS,
        "cnn": CNN_METRICS,
    }
    result_rows = []
    prediction_rows = []
    failures = []
    for model, predicted in predictions.items():
        metrics = calculate_metrics(
            actual_validation, predicted, base_validation, mase_scale
        )
        reference = stored_metric(metric_paths[model], model)
        seed_mae_values = [
            item["mae"] for item in reference_seed_metrics(model, actual_validation)
        ] if model in {"ann", "cnn"} else []
        seed_rmse_values = [
            item["rmse"] for item in reference_seed_metrics(model, actual_validation)
        ] if model in {"ann", "cnn"} else []

        checks = {}
        for metric in ("mae", "rmse"):
            checks[metric] = compare_metric(
                model, metric, metrics[metric], reference
            )
        passed = all(check["passed"] for check in checks.values())
        if not passed:
            failures.append(model)
        result_rows.append({
            "model": model,
            "fold": 5,
            "train_samples": int(train_mask.sum()),
            "validation_samples": int(validation_mask.sum()),
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "mase": metrics["mase"],
            "mae_ratio_to_naive": "",
            "rmse_ratio_to_naive": "",
            "reference_mae": reference["mae"],
            "reference_rmse": reference["rmse"],
            "reference_seed_mae_mean": reference.get("seed_mae_mean", ""),
            "reference_seed_mae_std": reference.get("seed_mae_std", ""),
            "reference_seed_rmse_mean": reference.get("seed_rmse_mean", ""),
            "reference_seed_rmse_std": reference.get("seed_rmse_std", ""),
            "rerun_seed_mae_min": min(seed_mae_values) if seed_mae_values else "",
            "rerun_seed_mae_max": max(seed_mae_values) if seed_mae_values else "",
            "rerun_seed_rmse_min": min(seed_rmse_values) if seed_rmse_values else "",
            "rerun_seed_rmse_max": max(seed_rmse_values) if seed_rmse_values else "",
            "mae_comparison": "PASS" if checks["mae"]["passed"] else "FAIL",
            "rmse_comparison": "PASS" if checks["rmse"]["passed"] else "FAIL",
            "mae_relative_difference": checks["mae"]["relative_difference"],
            "mae_allowed_difference": checks["mae"]["allowed_difference"],
            "mae_comparison_rule": checks["mae"]["comparison_rule"],
            "rmse_relative_difference": checks["rmse"]["relative_difference"],
            "rmse_allowed_difference": checks["rmse"]["allowed_difference"],
            "rmse_comparison_rule": checks["rmse"]["comparison_rule"],
            "model_comparison": "PASS" if passed else "FAIL",
        })
        for index, value in enumerate(predicted):
            prediction_rows.append({
                "fold": 5,
                "target_date": str(validation_dates[index]),
                "target_timestamp": str(validation_timestamps[index]),
                "model": model,
                "base_close": float(base_validation[index]),
                "actual_close": float(actual_validation[index]),
                "predicted_close": float(value),
            })

    naive_rmse = next(row["rmse"] for row in result_rows if row["model"] == "naive_close")
    naive_mae = next(row["mae"] for row in result_rows if row["model"] == "naive_close")
    for row in result_rows:
        row["mae_ratio_to_naive"] = row["mae"] / naive_mae
        row["rmse_ratio_to_naive"] = row["rmse"] / naive_rmse

    OUTPUT_DIR.mkdir(parents=False, exist_ok=False)
    write_csv(OUTPUT_DIR / "metrics.csv", result_rows)
    write_csv(OUTPUT_DIR / "predictions.csv", prediction_rows)
    provenance = {
        "status": "completed" if not failures else "comparison_failed",
        "purpose": "development-only fold-5 dry-run of sealed-test frozen configs",
        "track": "w12_h1_ohlc",
        "fold": 5,
        "cutoff_exclusive": CUTOFF,
        "train_samples": int(train_mask.sum()),
        "validation_samples": int(validation_mask.sum()),
        "test_values_or_labels_read": False,
        "sealed_test_runner_imported_or_called": False,
        "sealed_test_output_written": False,
        "models": frozen["models"],
        "source_artifacts": {
            "dataset_sha256": sha256_file(DATASET),
            "manifest_sha256": sha256_file(MANIFEST),
            "baseline_metrics_sha256": sha256_file(BASELINE_METRICS),
            "classic_metrics_sha256": sha256_file(CLASSIC_METRICS),
            "ann_metrics_sha256": sha256_file(ANN_METRICS),
            "cnn_metrics_sha256": sha256_file(CNN_METRICS),
        },
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "metric_tolerance_rule": "model-specific deterministic or seed-variance comparison below",
        "deterministic_metric_tolerance_rule":
            "relative difference <= 1e-6 for naive_close, moving_average_3, and ridge",
        "neural_metric_tolerance_rule":
            "absolute difference <= max(1e-8, stored per-seed standard deviation) for ann and cnn",
        "input_dtypes": {
            "dry_run_feature_dataset": str(x.dtype),
            "dry_run_target": str(y.dtype),
            "ridge_fit_features": "float64",
            "ridge_predict_features": "float64",
            "ann_cnn_features": str(x.dtype),
            "original_classic_runner_flattened_features": "float64",
            "original_neural_runner_features": "float32",
        },
        "training_package_versions": package_versions,
        "failed_models": failures,
    }
    with (OUTPUT_DIR / "provenance.json").open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for row in result_rows:
        print(
            f"{row['model']}: MAE={row['mae']:.9f} RMSE={row['rmse']:.9f} "
            f"comparison={row['model_comparison']}",
            flush=True,
        )
    print(f"DRYRUN_OUTPUT={OUTPUT_DIR}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
