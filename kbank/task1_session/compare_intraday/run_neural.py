"""Nested walk-forward ANN/CNN evaluation on the primary 5m track."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from build_dataset import make_outer_folds
from run_baselines import calculate_metrics, read_fold_mase_scale
from run_classic_ml import make_inner_folds
from analyze_classic_diagnostics import tick_size


ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
OUTPUT_DIR = RUN_DIR / "neural_v1"
SOURCE = ROOT / "data" / "KBANK_5m.csv"
PROTOCOL = Path(__file__).resolve().with_name("PROTOCOL.md")
REQUIREMENTS = TASK_DIR / "requirements-training.txt"
DATASET = RUN_DIR / "w12_h1_ohlc.npz"
SNAPSHOT = RUN_DIR / "KBANK_5m_pre_cutoff.csv"
BASELINE_METRICS = RUN_DIR / "baseline_v1" / "fold_metrics.csv"
BASELINE_PREDICTIONS = RUN_DIR / "baseline_v1" / "outer_predictions.csv"
CLASSIC_METRICS = RUN_DIR / "classic_ml_v1" / "fold_metrics.csv"
CLASSIC_PREDICTIONS = RUN_DIR / "classic_ml_v1" / "outer_predictions.csv"
CUTOFF = "2026-10-21"
EXPECTED_SOURCE_HASH = "5308e4b9f598a194de65198cde33d15e4833b6a893d12ba66203dafa41c1e1e8"
EXPECTED_PROTOCOL_HASH = "702c06ead983af047109872e44f8befbfa4876b8aa821d45519ecbad209a7488"
EXPECTED_REQUIREMENTS_HASH = "1a35e44f001a14c158e49ed6783a16a008cdc48b52e1a2464c4bec49f78de430"
EXPECTED_FOLD_COUNTS = ((8026, 760), (8786, 759), (9545, 760), (10305, 744), (11053, 734))
SEEDS = (0, 1, 2, 3, 4)
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
NEURAL_CONFIGS = {
    "ann": [
        {"hidden_width": 16, "dropout": 0.0, "weight_decay": 1e-4},
        {"hidden_width": 16, "dropout": 0.1, "weight_decay": 1e-3},
        {"hidden_width": 32, "dropout": 0.0, "weight_decay": 1e-3},
        {"hidden_width": 32, "dropout": 0.1, "weight_decay": 1e-4},
        {"hidden_width": 64, "dropout": 0.0, "weight_decay": 1e-4},
        {"hidden_width": 64, "dropout": 0.1, "weight_decay": 1e-3},
    ],
    "cnn": [
        {"channels": 8, "kernel": 3, "dropout": 0.0, "weight_decay": 1e-4},
        {"channels": 8, "kernel": 5, "dropout": 0.1, "weight_decay": 1e-3},
        {"channels": 8, "kernel": 3, "dropout": 0.1, "weight_decay": 1e-3},
        {"channels": 16, "kernel": 3, "dropout": 0.0, "weight_decay": 1e-3},
        {"channels": 16, "kernel": 5, "dropout": 0.1, "weight_decay": 1e-4},
        {"channels": 16, "kernel": 5, "dropout": 0.0, "weight_decay": 1e-3},
    ],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fit_feature_scaler(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x_train.ndim != 3 or not len(x_train) or not np.isfinite(x_train).all():
        raise ValueError("Scaler must receive finite, non-empty training windows.")
    mean = x_train.mean(axis=(0, 1), dtype=np.float64)
    scale = x_train.std(axis=(0, 1), dtype=np.float64)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return mean.astype(np.float32), scale.astype(np.float32)


def normalize_partitions(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    mean, scale = fit_feature_scaler(x_train)
    x_train_scaled = (x_train - mean[None, None, :]) / scale[None, None, :]
    x_eval_scaled = (x_eval - mean[None, None, :]) / scale[None, None, :]
    target_mean = float(np.mean(y_train))
    target_scale = float(np.std(y_train))
    if target_scale <= 1e-12:
        target_scale = 1.0
    y_train_scaled = (y_train - target_mean) / target_scale
    if not all(np.isfinite(a).all() for a in (x_train_scaled, x_eval_scaled, y_train_scaled)):
        raise ValueError("Fold normalization produced non-finite values.")
    return (
        torch.from_numpy(np.ascontiguousarray(x_train_scaled)),
        torch.from_numpy(np.ascontiguousarray(y_train_scaled.astype(np.float32))),
        torch.from_numpy(np.ascontiguousarray(x_eval_scaled)),
        target_mean,
        target_scale,
    )


def make_model(family: str, config: dict, window: int, channels: int) -> nn.Module:
    if family == "ann":
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(window * channels, config["hidden_width"]),
            nn.ReLU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["hidden_width"], 1),
        )
    elif family == "cnn":
        padding = config["kernel"] // 2
        model = nn.Sequential(
            nn.Conv1d(channels, config["channels"], config["kernel"], padding=padding),
            nn.ReLU(),
            nn.Dropout(config["dropout"]),
            nn.Conv1d(config["channels"], config["channels"], config["kernel"], padding=padding),
            nn.ReLU(),
            nn.Dropout(config["dropout"]),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(config["channels"], 1),
        )
    else:
        raise ValueError(f"Unknown neural family: {family}")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count > 5000:
        raise ValueError(f"{family} exceeds the 5,000-parameter cap: {parameter_count}")
    return model


def model_input(family: str, values: torch.Tensor) -> torch.Tensor:
    if family == "cnn":
        return values.transpose(1, 2)
    return values


def validation_close_predictions(
    family: str,
    model: nn.Module,
    x_validation: torch.Tensor,
    base_close: np.ndarray,
    target_mean: float,
    target_scale: float,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        normalized = model(model_input(family, x_validation)).reshape(-1).cpu().numpy()
    predicted_return = normalized.astype(np.float64) * target_scale + target_mean
    predicted_close = base_close * np.exp(predicted_return)
    if not np.isfinite(predicted_close).all() or np.any(predicted_close <= 0):
        raise ValueError(f"{family} produced invalid close-price predictions.")
    return predicted_close


def fit_with_early_stopping(
    family: str,
    config: dict,
    seed: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    validation_base: np.ndarray,
    validation_actual: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x_fit, y_fit, x_val, target_mean, target_scale = normalize_partitions(
        x_train, y_train, x_validation
    )
    model = make_model(family, config, x_train.shape[1], x_train.shape[2])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=config["weight_decay"],
    )
    best_rmse = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        permutation = torch.randperm(len(x_fit), generator=generator)
        for start in range(0, len(permutation), BATCH_SIZE):
            indices = permutation[start : start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            predicted = model(model_input(family, x_fit[indices])).reshape(-1)
            loss = torch.mean((predicted - y_fit[indices]) ** 2)
            loss.backward()
            optimizer.step()

        validation_close = validation_close_predictions(
            family, model, x_val, validation_base, target_mean, target_scale
        )
        rmse = float(np.sqrt(np.mean((validation_close - validation_actual) ** 2)))
        if rmse < best_rmse - 1e-12:
            best_rmse = rmse
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break

    if best_state is None or best_epoch == 0:
        raise RuntimeError(f"{family} did not produce a valid early-stopping checkpoint.")
    model.load_state_dict(best_state)
    prediction = validation_close_predictions(
        family, model, x_val, validation_base, target_mean, target_scale
    )
    return prediction, best_epoch, best_rmse


def fit_fixed_epochs(
    family: str,
    config: dict,
    seed: int,
    epochs: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    base_eval: np.ndarray,
) -> np.ndarray:
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x_fit, y_fit, x_val, target_mean, target_scale = normalize_partitions(
        x_train, y_train, x_eval
    )
    model = make_model(family, config, x_train.shape[1], x_train.shape[2])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=config["weight_decay"],
    )
    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(len(x_fit), generator=generator)
        for start in range(0, len(permutation), BATCH_SIZE):
            indices = permutation[start : start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            predicted = model(model_input(family, x_fit[indices])).reshape(-1)
            loss = torch.mean((predicted - y_fit[indices]) ** 2)
            loss.backward()
            optimizer.step()
    return validation_close_predictions(
        family, model, x_val, base_eval, target_mean, target_scale
    )


def select_configuration(
    family: str,
    config_index: int,
    config: dict,
    x: np.ndarray,
    y: np.ndarray,
    base_close: np.ndarray,
    target_close: np.ndarray,
    target_dates: np.ndarray,
    outer_train_dates: list[str],
) -> dict:
    fold_results = []
    for inner_fold in make_inner_folds(outer_train_dates):
        train_mask = np.isin(target_dates, inner_fold["train_dates"])
        validation_mask = np.isin(target_dates, inner_fold["validation_dates"])
        embargo_mask = np.isin(target_dates, inner_fold["embargo_dates"])
        if np.any((train_mask | validation_mask) & embargo_mask):
            raise ValueError("Inner embargo date entered fit/validation.")
        if not train_mask.any() or not validation_mask.any():
            raise ValueError("Empty inner partition.")
        if np.any(target_dates[validation_mask] >= CUTOFF):
            raise ValueError("Inner validation reaches the test cutoff.")

        seed_predictions = []
        epochs = []
        seed_rmses = []
        for seed in SEEDS:
            predicted_close, best_epoch, best_rmse = fit_with_early_stopping(
                family,
                config,
                seed,
                x[train_mask],
                y[train_mask],
                x[validation_mask],
                base_close[validation_mask],
                target_close[validation_mask],
            )
            seed_predictions.append(predicted_close)
            epochs.append(best_epoch)
            seed_rmses.append(best_rmse)
        mean_prediction = np.mean(np.stack(seed_predictions), axis=0)
        pooled_rmse = float(np.sqrt(np.mean((mean_prediction - target_close[validation_mask]) ** 2)))
        fold_results.append(
            {
                "inner_fold": inner_fold["fold"],
                "validation_rmse_seed_ensemble": pooled_rmse,
                "seed_rmse_mean": float(np.mean(seed_rmses)),
                "seed_rmse_std": float(np.std(seed_rmses, ddof=1)),
                "seed_best_epochs": epochs,
            }
        )
        print(
            f"{family} config={config_index + 1}/6 inner_fold={inner_fold['fold']}/3 "
            f"ensemble_RMSE={pooled_rmse:.6f} best_epochs={epochs}",
            flush=True,
        )
    return {
        "config_index": config_index,
        "config": config,
        "mean_inner_rmse": float(
            np.mean([item["validation_rmse_seed_ensemble"] for item in fold_results])
        ),
        "inner_fold_results": fold_results,
    }


def load_baseline_rows() -> dict[tuple[int, str], dict]:
    rows = {}
    with BASELINE_METRICS.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rows[(int(row["fold"]), row["model"])] = row
    return rows


def load_moving_average_predictions() -> dict[tuple[int, str, str], float]:
    result = {}
    with BASELINE_PREDICTIONS.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] != "moving_average_3":
                continue
            key = (int(row["fold"]), row["target_date"], row["target_timestamp"])
            result[key] = float(row["predicted_close"])
    return result


def run_family(
    family: str,
    x: np.ndarray,
    y: np.ndarray,
    base_close: np.ndarray,
    target_close: np.ndarray,
    target_dates: np.ndarray,
    target_timestamps: np.ndarray,
    outer_folds: list[dict],
    baseline_metrics: dict,
    moving_average_predictions: dict[tuple[int, str, str], float],
    report_markdown: dict,
) -> tuple[list[dict], list[dict], list[dict]]:
    metrics_rows = []
    selections = []
    predictions = []
    for outer in outer_folds:
        fold_number = outer["fold"]
        train_mask = np.isin(target_dates, outer["train_dates"])
        validation_mask = np.isin(target_dates, outer["validation_dates"])
        embargo_mask = np.isin(target_dates, outer["embargo_dates"])
        counts = (int(train_mask.sum()), int(validation_mask.sum()))
        if counts != EXPECTED_FOLD_COUNTS[fold_number - 1]:
            raise ValueError(f"Unexpected primary fold counts in fold {fold_number}: {counts}")
        if np.any((train_mask | validation_mask) & embargo_mask):
            raise ValueError("Outer embargo date entered a fit or validation partition.")
        if np.any(target_dates[validation_mask] >= CUTOFF):
            raise ValueError("Outer validation reaches the test cutoff.")
        outer_train_dates = outer["train_dates"]
        config_results = [
            select_configuration(
                family,
                index,
                config,
                x,
                y,
                base_close,
                target_close,
                target_dates,
                outer_train_dates,
            )
            for index, config in enumerate(NEURAL_CONFIGS[family])
        ]
        selected = min(
            config_results,
            key=lambda result: (result["mean_inner_rmse"], result["config_index"]),
        )
        all_best_epochs = [
            epoch
            for fold_result in selected["inner_fold_results"]
            for epoch in fold_result["seed_best_epochs"]
        ]
        refit_epochs = max(1, int(np.median(all_best_epochs)))
        selections.append(
            {
                "outer_fold": fold_number,
                "family": family,
                "selected_config_index": selected["config_index"],
                "selected_config": json.dumps(selected["config"], sort_keys=True),
                "mean_inner_rmse": selected["mean_inner_rmse"],
                "selected_inner_seed_best_epochs": json.dumps(all_best_epochs),
                "outer_refit_epochs_median_inner": refit_epochs,
                "all_config_scores": json.dumps(config_results, sort_keys=True),
            }
        )
        print(
            f"{family} selected outer_fold={fold_number}/5 config={selected['config_index'] + 1}/6 "
            f"epochs={refit_epochs}; starting outer refits (no early stopping here)",
            flush=True,
        )

        validation_base = base_close[validation_mask]
        validation_actual = target_close[validation_mask]
        seed_forecasts = {}
        for seed in SEEDS:
            seed_forecasts[seed] = fit_fixed_epochs(
                family,
                selected["config"],
                seed,
                refit_epochs,
                x[train_mask],
                y[train_mask],
                x[validation_mask],
                validation_base,
            )
        ensemble = np.mean(np.stack(list(seed_forecasts.values())), axis=0)
        mase_scale = read_fold_mase_scale(set(outer["train_dates"]))
        ensemble_metrics = calculate_metrics(
            validation_actual, ensemble, validation_base, mase_scale
        )
        validation_indices = np.flatnonzero(validation_mask)
        moving_average = np.asarray(
            [
                moving_average_predictions[
                    (fold_number, target_dates[index], target_timestamps[index])
                ]
                for index in validation_indices
            ],
            dtype=np.float64,
        )
        moving_average_rmse = float(
            np.sqrt(np.mean((moving_average - validation_actual) ** 2))
        )
        baseline_naive = baseline_metrics[(fold_number, "naive_close")]
        row = {
            "fold": fold_number,
            "model": family,
            "selected_config_index": selected["config_index"],
            "selected_config": json.dumps(selected["config"], sort_keys=True),
            "outer_refit_epochs": refit_epochs,
            "train_samples": counts[0],
            "validation_samples": counts[1],
            "mase_scale_fit_only": mase_scale,
            **ensemble_metrics,
        }
        per_seed_metrics = [
            calculate_metrics(validation_actual, predicted, validation_base, mase_scale)
            for predicted in seed_forecasts.values()
        ]
        for metric in ("mae", "rmse", "mape", "mase"):
            row[f"{metric}_ratio_to_naive"] = ensemble_metrics[metric] / float(
                baseline_naive[metric]
            )
            values = [item[metric] for item in per_seed_metrics]
            row[f"seed_{metric}_mean"] = float(np.mean(values))
            row[f"seed_{metric}_std"] = float(np.std(values, ddof=1))
        directional_values = [item["directional_accuracy"] for item in per_seed_metrics]
        row["seed_directional_accuracy_mean"] = float(np.mean(directional_values))
        row["seed_directional_accuracy_std"] = float(np.std(directional_values, ddof=1))
        row["directional_accuracy_minus_50pct"] = ensemble_metrics["directional_accuracy"] - 0.5
        row["unchanged_close_fraction"] = float(
            np.mean(validation_actual == validation_base)
        )
        changed_mask = validation_actual != validation_base
        row["changed_actual_samples"] = int(changed_mask.sum())
        row["directional_accuracy_changed_actual"] = (
            float(np.mean((ensemble[changed_mask] > validation_base[changed_mask]) ==
                          (validation_actual[changed_mask] > validation_base[changed_mask])))
            if changed_mask.any()
            else ""
        )
        row["less_than_one_tick_fraction"] = float(
            np.mean(
                [
                    abs(prediction - base) < tick_size(float(base))
                    for prediction, base in zip(ensemble, validation_base)
                ]
            )
        )
        row["less_than_one_tick_count"] = int(
            round(row["less_than_one_tick_fraction"] * counts[1])
        )
        row["moving_average_3_rmse"] = moving_average_rmse
        row["rmse_ratio_to_moving_average_3"] = row["rmse"] / moving_average_rmse
        changed_directional_values = []
        if changed_mask.any():
            for predicted in seed_forecasts.values():
                changed_directional_values.append(
                    float(
                        np.mean(
                            (predicted[changed_mask] > validation_base[changed_mask])
                            == (validation_actual[changed_mask] > validation_base[changed_mask])
                        )
                    )
                )
        row["seed_changed_directional_accuracy_mean"] = (
            float(np.mean(changed_directional_values)) if changed_directional_values else ""
        )
        row["seed_changed_directional_accuracy_std"] = (
            float(np.std(changed_directional_values, ddof=1))
            if len(changed_directional_values) > 1
            else 0.0
        )
        metrics_rows.append(row)

        indices = validation_indices
        for local_index, sample_index in enumerate(indices):
            for seed in SEEDS:
                predictions.append(
                    {
                        "fold": fold_number,
                        "model": family,
                        "seed": seed,
                        "target_date": target_dates[sample_index],
                        "target_timestamp": target_timestamps[sample_index],
                        "base_close": validation_base[local_index],
                        "actual_close": validation_actual[local_index],
                        "predicted_close": seed_forecasts[seed][local_index],
                    }
                )
            predictions.append(
                {
                    "fold": fold_number,
                    "model": family,
                    "seed": "mean",
                    "target_date": target_dates[sample_index],
                    "target_timestamp": target_timestamps[sample_index],
                    "base_close": validation_base[local_index],
                    "actual_close": validation_actual[local_index],
                    "predicted_close": ensemble[local_index],
                }
            )
        print(
            f"{family} outer_fold={fold_number}/5 MAE={row['mae']:.6f} "
            f"RMSE={row['rmse']:.6f} RMSE/naive={row['rmse_ratio_to_naive']:.4f}",
            flush=True,
        )
    report_markdown[family] = metrics_rows
    return metrics_rows, selections, predictions


def write_family_report(family: str, rows: list[dict], path: Path) -> None:
    lines = [
        f"# {family.upper()} primary-track results",
        "",
        "Five outer-fold results for `W=12`, `h=1`, OHLC, on development data "
        "before 2026-10-21 only. Hyperparameters and epochs were selected using "
        "the three inner folds only. Outer validation was used only for final "
        "fold scoring. No test labels or metrics were read.",
        "",
        "Directional accuracy treats ties as non-up. Conditional directional "
        "accuracy excludes rows where actual close did not change.",
        "",
        "| Fold | Config | Epochs | MAE | RMSE | MAE/naive | RMSE/naive | RMSE/MA3 | <1 tick | MAPE/naive | MASE/naive | Dir. acc. | Changed-only dir. acc. | Seed RMSE mean ± SD |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        changed = row["directional_accuracy_changed_actual"]
        changed_text = f"{changed:.4f}" if changed != "" else "n/a"
        lines.append(
            f"| {row['fold']} | `{row['selected_config']}` | {row['outer_refit_epochs']} | "
            f"{row['mae']:.6f} | {row['rmse']:.6f} | {row['mae_ratio_to_naive']:.4f} | "
            f"{row['rmse_ratio_to_naive']:.4f} | {row['rmse_ratio_to_moving_average_3']:.4f} | "
            f"{row['less_than_one_tick_fraction']:.2%} | {row['mape_ratio_to_naive']:.4f} | "
            f"{row['mase_ratio_to_naive']:.4f} | {row['directional_accuracy']:.4f} | "
            f"{changed_text} | {row['seed_rmse_mean']:.6f} ± {row['seed_rmse_std']:.6f} |"
        )
    lines.extend(["", "Results are descriptive development metrics; inferential bootstrap comparisons remain pending.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite neural run: {OUTPUT_DIR}")
    required = (
        SOURCE,
        PROTOCOL,
        REQUIREMENTS,
        DATASET,
        SNAPSHOT,
        BASELINE_METRICS,
        BASELINE_PREDICTIONS,
        CLASSIC_METRICS,
        CLASSIC_PREDICTIONS,
    )
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("Required frozen source, protocol, data, or prior model artifacts are missing.")
    source_hash_before = sha256_file(SOURCE)
    if source_hash_before != EXPECTED_SOURCE_HASH:
        raise ValueError("Source data hash differs from the approved development snapshot.")
    protocol_hash = sha256_file(PROTOCOL)
    requirements_hash = sha256_file(REQUIREMENTS)
    if protocol_hash != EXPECTED_PROTOCOL_HASH:
        raise ValueError("Protocol differs from the amended version approved for this run.")
    if requirements_hash != EXPECTED_REQUIREMENTS_HASH:
        raise ValueError("Training requirements differ from the frozen package pins.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    provenance_path = OUTPUT_DIR / "training_provenance.json"
    provenance = {
        "status": "started",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "protocol_builder_tests_commit": subprocess.check_output(
            ["git", "rev-parse", "22b48ea"], cwd=ROOT, text=True
        ).strip(),
        "branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip(),
        "protocol_sha256": protocol_hash,
        "requirements_sha256": requirements_hash,
        "runner_sha256": sha256_file(Path(__file__)),
        "source_sha256": source_hash_before,
        "source_rows_before_cutoff": 19944,
        "source_file_will_not_be_modified": True,
        "development_snapshot_sha256": sha256_file(SNAPSHOT),
        "primary_track_sha256": sha256_file(DATASET),
        "track": "w12_h1_ohlc",
        "cutoff_exclusive": CUTOFF,
        "outer_folds": 5,
        "inner_folds_per_outer_fold": 3,
        "embargo_dates_per_fold": 1,
        "configs_per_family": 6,
        "seeds": list(SEEDS),
        "early_stopping": {
            "validation": "inner fold only",
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "selection_metric": "validation price RMSE after inverse transform",
            "outer_fold_early_stopping": False,
            "outer_refit_epochs": "median best epoch over selected config's 3 inner folds x 5 seeds",
        },
        "models": NEURAL_CONFIGS,
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "test_labels_or_metrics_read": False,
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(DATASET, allow_pickle=False) as data:
        x = data["X"].astype(np.float32)
        y = data["y_log_return"].astype(np.float64)
        base_close = data["base_close"].astype(np.float64)
        target_close = data["target_close"].astype(np.float64)
        target_dates = data["target_date"]
        target_timestamps = data["target_timestamp"]
        channels = data["channels"].tolist()
    if x.shape[1:] != (12, 4) or channels != ["open", "high", "low", "close"]:
        raise ValueError("Expected the frozen primary W=12, four-channel OHLC track.")
    if np.any(target_dates >= CUTOFF):
        raise ValueError("Primary track contains data at or after the cutoff.")
    if not np.allclose(base_close * np.exp(y), target_close, rtol=1e-10, atol=1e-9):
        raise ValueError("Log-return target inversion check failed.")

    outer_folds = make_outer_folds(sorted(set(target_dates.tolist())))
    baseline_metrics = load_baseline_rows()
    moving_average_predictions = load_moving_average_predictions()
    shared_reports = {}
    all_metrics = []
    all_selections = []
    all_predictions = []
    timing_rows = []
    for family in ("ann", "cnn"):
        start = time.perf_counter()
        rows, selections, predictions = run_family(
            family,
            x,
            y,
            base_close,
            target_close,
            target_dates,
            target_timestamps,
            outer_folds,
            baseline_metrics,
            moving_average_predictions,
            shared_reports,
        )
        elapsed = time.perf_counter() - start
        timing_rows.append({"family": family, "elapsed_seconds": elapsed})
        all_metrics.extend(rows)
        all_selections.extend(selections)
        all_predictions.extend(predictions)
        write_family_report(
            family,
            rows,
            OUTPUT_DIR / f"{family.upper()}_RESULTS.md",
        )
        write_csv(
            OUTPUT_DIR / f"{family.lower()}_fold_metrics.csv",
            list(rows[0].keys()),
            rows,
        )
        write_csv(
            OUTPUT_DIR / f"{family.lower()}_inner_selections.csv",
            list(selections[0].keys()),
            selections,
        )
        write_csv(
            OUTPUT_DIR / f"{family.lower()}_outer_predictions.csv",
            ["fold", "model", "seed", "target_date", "target_timestamp", "base_close", "actual_close", "predicted_close"],
            predictions,
        )

    write_csv(OUTPUT_DIR / "training_times.csv", ["family", "elapsed_seconds"], timing_rows)
    source_hash_after = sha256_file(SOURCE)
    if source_hash_after != source_hash_before:
        raise RuntimeError("Source data changed during neural training.")
    provenance.update(
        {
            "status": "completed",
            "source_sha256_after_run": source_hash_after,
            "source_unchanged_during_run": True,
            "test_labels_or_metrics_read": False,
            "elapsed_seconds_by_family": {
                row["family"]: row["elapsed_seconds"] for row in timing_rows
            },
            "completed_outer_fold_rows": len(all_metrics),
            "completed_outer_predictions": len(all_predictions),
        }
    )
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "status": "completed",
            "run_directory": str(OUTPUT_DIR.relative_to(TASK_DIR)),
            "families": ["ann", "cnn"],
            "outer_folds_each": len(outer_folds),
            "metrics_rows": len(all_metrics),
            "elapsed_seconds": {row["family"]: row["elapsed_seconds"] for row in timing_rows},
            "source_sha256": source_hash_after,
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
