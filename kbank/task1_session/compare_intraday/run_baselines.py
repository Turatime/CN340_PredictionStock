"""Evaluate fixed baselines on the frozen primary 5m development folds."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np

from build_dataset import make_outer_folds


ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
OUTPUT_DIR = RUN_DIR / "baseline_v1"
SOURCE = ROOT / "data" / "KBANK_5m.csv"
PROTOCOL = Path(__file__).resolve().with_name("PROTOCOL.md")
DATASET = RUN_DIR / "w12_h1_ohlc.npz"
SNAPSHOT = RUN_DIR / "KBANK_5m_pre_cutoff.csv"
CUTOFF = "2026-10-21"
EXPECTED_SOURCE_HASH = "5308e4b9f598a194de65198cde33d15e4833b6a893d12ba66203dafa41c1e1e8"
EXPECTED_FOLD_COUNTS = ((8026, 760), (8786, 759), (9545, 760), (10305, 744), (11053, 734))
BASELINES = ("naive_close", "drift", "moving_average_3")
CONFIG = {
    "track": "w12_h1_ohlc",
    "cutoff_exclusive": CUTOFF,
    "models": BASELINES,
    "drift": "mean fit-fold h=1 log return; close_t * exp(mean_return)",
    "moving_average_3": "mean of the last three close values in the input window",
    "metrics": ("MAE", "RMSE", "MAPE", "MASE", "directional_accuracy"),
    "primary_metric": "RMSE",
    "training_config_budget_for_fitted_models": 6,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    base_close: np.ndarray,
    mase_scale: float,
) -> dict[str, float]:
    if not (actual.shape == predicted.shape == base_close.shape) or actual.ndim != 1:
        raise ValueError("Metric inputs must be same-length one-dimensional arrays.")
    if len(actual) == 0 or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metric inputs must be non-empty and finite.")
    if np.any(actual <= 0) or np.any(predicted <= 0) or np.any(base_close <= 0):
        raise ValueError("Close prices must be positive.")
    if not np.isfinite(mase_scale) or mase_scale <= 0:
        raise ValueError("The fit-fold MASE scale must be finite and positive.")

    errors = predicted - actual
    actual_direction = actual > base_close
    predicted_direction = predicted > base_close
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mape": float(np.mean(np.abs(errors) / actual) * 100.0),
        "mase": float(np.mean(np.abs(errors)) / mase_scale),
        "directional_accuracy": float(np.mean(actual_direction == predicted_direction)),
    }


def moving_average_3_price(
    features: np.ndarray,
    base_close: np.ndarray,
    close_channel: int,
) -> np.ndarray:
    if features.ndim != 3 or base_close.ndim != 1 or len(features) != len(base_close):
        raise ValueError("Moving-average inputs have incompatible shapes.")
    if features.shape[1] < 3 or not 0 <= close_channel < features.shape[2]:
        raise ValueError("Moving-average window or close channel is invalid.")
    mean_relative_close = np.mean(features[:, -3:, close_channel], axis=1)
    return base_close * (1.0 + mean_relative_close)


def read_fold_mase_scale(train_dates: set[str]) -> float:
    by_session: dict[tuple[str, str], list[tuple[datetime, float]]] = defaultdict(list)
    with SNAPSHOT.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = datetime.fromisoformat(row["datetime"])
            date_text = timestamp.date().isoformat()
            clock = timestamp.time().replace(tzinfo=None)
            if date_text not in train_dates:
                continue
            if time(9, 55) <= clock <= time(12, 25):
                session = "morning"
            elif time(13, 55) <= clock <= time(16, 25):
                session = "afternoon"
            else:
                continue
            by_session[(date_text, session)].append((timestamp, float(row["close"])))

    absolute_changes = []
    for bars in by_session.values():
        bars.sort(key=lambda item: item[0])
        for (prior_time, prior_close), (next_time, next_close) in zip(bars, bars[1:]):
            if next_time - prior_time == timedelta(minutes=5):
                absolute_changes.append(abs(next_close - prior_close))
    if not absolute_changes:
        raise ValueError("No consecutive observed fit-fold close pairs for MASE.")
    scale = float(np.mean(absolute_changes))
    if scale <= 0:
        raise ValueError("The fit-fold MASE scale is zero.")
    return scale


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def current_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite baseline run: {OUTPUT_DIR}")
    if not all(path.is_file() for path in (SOURCE, PROTOCOL, DATASET, SNAPSHOT)):
        raise FileNotFoundError("Required frozen protocol, source, or development artifacts are missing.")

    source_hash_before = sha256_file(SOURCE)
    if source_hash_before != EXPECTED_SOURCE_HASH:
        raise ValueError("Source data hash differs from the approved development snapshot.")
    dataset_provenance = json.loads((RUN_DIR / "provenance.json").read_text(encoding="utf-8"))
    if dataset_provenance["source"]["source_rows_before_cutoff_including_exact_duplicates"] != 19944:
        raise ValueError("Source row count before cutoff differs from the approved snapshot.")
    protocol_hash = sha256_file(PROTOCOL)
    dataset_hash = sha256_file(DATASET)
    snapshot_hash = sha256_file(SNAPSHOT)
    script_hash = sha256_file(Path(__file__))
    commit = current_commit()
    protocol_commit = subprocess.check_output(
        ["git", "rev-parse", "22b48ea"], cwd=ROOT, text=True
    ).strip()

    config_hash = hashlib.sha256(
        json.dumps(CONFIG, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    provenance_path = OUTPUT_DIR / "training_provenance.json"
    provenance = {
        "status": "started",
        "commit": commit,
        "protocol_builder_tests_commit": protocol_commit,
        "branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip(),
        "protocol_sha256": protocol_hash,
        "baseline_runner_sha256": script_hash,
        "config_sha256": config_hash,
        "source_sha256": source_hash_before,
        "source_rows_before_cutoff": 19944,
        "source_file_will_not_be_modified": True,
        "development_snapshot_sha256": snapshot_hash,
        "primary_track_sha256": dataset_hash,
        "track": CONFIG["track"],
        "cutoff_exclusive": CUTOFF,
        "folds": 5,
        "embargo_dates_per_fold": 1,
        "configured_fitted_model_budget": 6,
        "baseline_models": list(BASELINES),
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "test_labels_or_metrics_read": False,
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with np.load(DATASET, allow_pickle=False) as data:
        features = data["X"]
        log_returns = data["y_log_return"]
        base_close = data["base_close"]
        target_close = data["target_close"]
        target_dates = data["target_date"]
        target_timestamps = data["target_timestamp"]
        channels = data["channels"].tolist()

    if channels != ["open", "high", "low", "close"]:
        raise ValueError(f"Unexpected primary track channels: {channels!r}")
    if np.any(target_dates >= CUTOFF):
        raise ValueError("Primary track contains a target on or after the cutoff.")
    if not np.allclose(base_close * np.exp(log_returns), target_close, rtol=1e-10, atol=1e-9):
        raise ValueError("Primary log-return targets do not invert to target close.")

    folds = make_outer_folds(sorted(set(target_dates.tolist())))
    rows = []
    prediction_rows = []
    for fold, expected_counts in zip(folds, EXPECTED_FOLD_COUNTS):
        train_mask = np.isin(target_dates, fold["train_dates"])
        validation_mask = np.isin(target_dates, fold["validation_dates"])
        actual_counts = (int(train_mask.sum()), int(validation_mask.sum()))
        if actual_counts != expected_counts:
            raise ValueError(f"Fold {fold['fold']} counts changed: {actual_counts!r}")
        embargo_mask = np.isin(target_dates, fold["embargo_dates"])
        if np.any(train_mask & validation_mask) or np.any((train_mask | validation_mask) & embargo_mask):
            raise ValueError(f"Fold {fold['fold']} has overlapping or embargo samples.")
        if np.any(target_dates[validation_mask] >= CUTOFF):
            raise ValueError(f"Fold {fold['fold']} validation reaches the cutoff.")

        fit_dates = set(fold["train_dates"])
        mase_scale = read_fold_mase_scale(fit_dates)
        mean_log_return = float(np.mean(log_returns[train_mask]))
        train_up = int(np.sum(target_close[train_mask] > base_close[train_mask]))
        train_non_up = int(train_mask.sum()) - train_up
        majority_is_up = train_up > train_non_up

        val_base = base_close[validation_mask]
        val_actual = target_close[validation_mask]
        val_features = features[validation_mask]
        validation_indices = np.flatnonzero(validation_mask)
        forecasts = {
            "naive_close": val_base.copy(),
            "drift": val_base * np.exp(mean_log_return),
            "moving_average_3": moving_average_3_price(
                val_features, val_base, channels.index("close")
            ),
        }
        majority_predictions = val_base + (1.0 if majority_is_up else -1.0)
        majority_accuracy = float(np.mean((val_actual > val_base) == (majority_predictions > val_base)))

        fold_metrics = {}
        for model_name, forecast in forecasts.items():
            metrics = calculate_metrics(val_actual, forecast, val_base, mase_scale)
            fold_metrics[model_name] = metrics
            row = {
                "fold": fold["fold"],
                "train_samples": actual_counts[0],
                "validation_samples": actual_counts[1],
                "mase_scale_fit_only": mase_scale,
                "mean_fit_log_return": mean_log_return,
                "majority_direction_fit": "up" if majority_is_up else "non_up",
                "majority_directional_accuracy": majority_accuracy,
                "directional_accuracy_minus_50pct": metrics["directional_accuracy"] - 0.5,
                "directional_accuracy_minus_majority": (
                    metrics["directional_accuracy"] - majority_accuracy
                ),
                "model": model_name,
                **metrics,
            }
            rows.append(row)
            for index, forecast_value in enumerate(forecast):
                sample_index = validation_indices[index]
                prediction_rows.append(
                    {
                        "fold": fold["fold"],
                        "model": model_name,
                        "target_date": target_dates[sample_index],
                        "target_timestamp": target_timestamps[sample_index],
                        "base_close": val_base[index],
                        "actual_close": val_actual[index],
                        "predicted_close": forecast_value,
                    }
                )

        naive_metrics = fold_metrics["naive_close"]
        for row in rows[-len(BASELINES):]:
            for metric in ("mae", "rmse", "mape", "mase"):
                row[f"{metric}_ratio_to_naive"] = row[metric] / naive_metrics[metric]

    metric_fields = [
        "mae", "rmse", "mape", "mase", "directional_accuracy",
        "mae_ratio_to_naive", "rmse_ratio_to_naive",
        "mape_ratio_to_naive", "mase_ratio_to_naive",
    ]
    row_fields = [
        "fold", "train_samples", "validation_samples", "mase_scale_fit_only",
        "mean_fit_log_return", "majority_direction_fit", "majority_directional_accuracy",
        "directional_accuracy_minus_50pct", "directional_accuracy_minus_majority",
        "model", *metric_fields,
    ]
    write_csv(OUTPUT_DIR / "fold_metrics.csv", row_fields, rows)
    write_csv(
        OUTPUT_DIR / "outer_predictions.csv",
        ["fold", "model", "target_date", "target_timestamp", "base_close", "actual_close", "predicted_close"],
        prediction_rows,
    )
    source_hash_after = sha256_file(SOURCE)
    if source_hash_after != source_hash_before:
        raise RuntimeError("Source file changed during baseline evaluation.")
    provenance.update(
        {
            "status": "completed",
            "source_sha256_after_run": source_hash_after,
            "source_unchanged_during_run": True,
            "outer_predictions": len(prediction_rows),
            "models_trained": False,
        }
    )
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "completed",
        "run_directory": str(OUTPUT_DIR.relative_to(TASK_DIR)),
        "outer_folds": len(folds),
        "baseline_rows": len(rows),
        "prediction_rows": len(prediction_rows),
        "source_sha256": source_hash_after,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
