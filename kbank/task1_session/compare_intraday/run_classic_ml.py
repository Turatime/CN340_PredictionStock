"""Nested walk-forward evaluation of the frozen classical-ML candidates."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import sklearn
import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from build_dataset import make_outer_folds
from run_baselines import calculate_metrics, read_fold_mase_scale


ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
OUTPUT_DIR = RUN_DIR / "classic_ml_v1"
SOURCE = ROOT / "data" / "KBANK_5m.csv"
PROTOCOL = Path(__file__).resolve().with_name("PROTOCOL.md")
REQUIREMENTS = TASK_DIR / "requirements-training.txt"
DATASET = RUN_DIR / "w12_h1_ohlc.npz"
SNAPSHOT = RUN_DIR / "KBANK_5m_pre_cutoff.csv"
BASELINE_METRICS = RUN_DIR / "baseline_v1" / "fold_metrics.csv"
CUTOFF = "2026-10-21"
EXPECTED_SOURCE_HASH = "5308e4b9f598a194de65198cde33d15e4833b6a893d12ba66203dafa41c1e1e8"
EXPECTED_FOLD_COUNTS = ((8026, 760), (8786, 759), (9545, 760), (10305, 744), (11053, 734))
SEEDS = (0, 1, 2, 3, 4)
CONFIGS = {
    "ridge": [{"alpha": alpha} for alpha in (1e-4, 1e-3, 1e-2, 0.1, 1, 10)],
    "lasso": [{"alpha": alpha} for alpha in (1e-4, 1e-3, 1e-2, 0.1, 1, 10)],
    "random_forest": [
        {"n_estimators": 200, "max_depth": depth, "min_samples_leaf": leaf}
        for depth, leaf in ((3, 5), (3, 20), (5, 5), (5, 20), (8, 5), (8, 20))
    ],
    "xgboost": [
        {"max_depth": depth, "learning_rate": rate, "n_estimators": estimators}
        for depth, rate, estimators in (
            (2, 0.03, 100),
            (2, 0.03, 300),
            (2, 0.1, 100),
            (3, 0.03, 100),
            (3, 0.1, 100),
            (3, 0.1, 300),
        )
    ],
    "rbf_svr": [
        {"C": c_value, "epsilon": epsilon, "gamma": "scale"}
        for c_value in (0.1, 1, 10)
        for epsilon in (0.001, 0.01)
    ],
}
STOCHASTIC_MODELS = {"random_forest", "xgboost"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_inner_folds(dates: list[str]) -> list[dict]:
    validation_dates = 20
    fold_count = 3
    first_validation_index = len(dates) - fold_count * validation_dates
    if first_validation_index <= 1:
        raise ValueError("Not enough fit dates for three expanding inner folds.")
    folds = []
    for index in range(fold_count):
        start = first_validation_index + index * validation_dates
        embargo_index = start - 1
        folds.append(
            {
                "fold": index + 1,
                "train_dates": dates[:embargo_index],
                "embargo_dates": [dates[embargo_index]],
                "validation_dates": dates[start : start + validation_dates],
            }
        )
    return folds


def new_model(model_name: str, config: dict, seed: int):
    if model_name == "ridge":
        estimator = Ridge(alpha=config["alpha"])
    elif model_name == "lasso":
        estimator = Lasso(alpha=config["alpha"], max_iter=10000, tol=1e-4)
    elif model_name == "random_forest":
        estimator = RandomForestRegressor(
            **config,
            random_state=seed,
            n_jobs=1,
        )
    elif model_name == "xgboost":
        estimator = XGBRegressor(
            **config,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    elif model_name == "rbf_svr":
        estimator = SVR(kernel="rbf", cache_size=512, **config)
    else:
        raise ValueError(f"Unknown classical model: {model_name}")
    return make_pipeline(StandardScaler(), estimator)


def seed_list(model_name: str) -> tuple[int, ...]:
    return SEEDS if model_name in STOCHASTIC_MODELS else (0,)


def predictions_for_config(
    model_name: str,
    config: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
) -> dict[int, np.ndarray]:
    if x_train.ndim != 2 or x_eval.ndim != 2 or x_train.shape[1] != x_eval.shape[1]:
        raise ValueError("Classical model features must have matching 2D shapes.")
    if len(x_train) != len(y_train) or not len(x_train) or not len(x_eval):
        raise ValueError("Classical model partitions must be non-empty and aligned.")
    results = {}
    for seed in seed_list(model_name):
        model = new_model(model_name, config, seed)
        model.fit(x_train, y_train)
        predicted = np.asarray(model.predict(x_eval), dtype=np.float64)
        if predicted.shape != (len(x_eval),) or not np.isfinite(predicted).all():
            raise ValueError(f"{model_name} produced invalid log-return predictions.")
        results[seed] = predicted
    return results


def select_config(
    model_name: str,
    x: np.ndarray,
    y: np.ndarray,
    base_close: np.ndarray,
    target_close: np.ndarray,
    target_dates: np.ndarray,
    outer_train_dates: list[str],
) -> tuple[dict, list[dict]]:
    scores = []
    inner_folds = make_inner_folds(outer_train_dates)
    for config_index, config in enumerate(CONFIGS[model_name]):
        fold_scores = []
        for fold in inner_folds:
            train_mask = np.isin(target_dates, fold["train_dates"])
            validation_mask = np.isin(target_dates, fold["validation_dates"])
            embargo_mask = np.isin(target_dates, fold["embargo_dates"])
            if np.any((train_mask | validation_mask) & embargo_mask):
                raise ValueError("Inner embargo date entered a fit or validation partition.")
            if not train_mask.any() or not validation_mask.any():
                raise ValueError(f"Empty inner partition for {model_name} fold {fold['fold']}.")
            seed_predictions = predictions_for_config(
                model_name, config, x[train_mask], y[train_mask], x[validation_mask]
            )
            predicted_close = np.mean(
                np.stack(
                    [
                        base_close[validation_mask] * np.exp(predicted_return)
                        for predicted_return in seed_predictions.values()
                    ]
                ),
                axis=0,
            )
            if np.any(target_dates[validation_mask] >= CUTOFF):
                raise ValueError("Inner validation reaches the sealed-test cutoff.")
            error = predicted_close - target_close[validation_mask]
            fold_scores.append(float(np.sqrt(np.mean(error**2))))
        scores.append(
            {
                "config_index": config_index,
                "config": config,
                "mean_inner_rmse": float(np.mean(fold_scores)),
                "inner_fold_rmse": fold_scores,
            }
        )
    selected = min(scores, key=lambda row: (row["mean_inner_rmse"], row["config_index"]))
    return selected, scores


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def markdown_report(metrics_rows: list[dict]) -> str:
    lines = [
        "# Classical ML primary-track results",
        "",
        "Development-only outer-fold results for `W=12`, `h=1`, OHLC. All errors "
        "are computed on predicted close prices. No sealed-test labels or metrics "
        "were read.",
        "",
        "Directional accuracy compares up (`predicted close > close_t`) with "
        "non-up; exact ties, including unchanged actual prices, count as non-up.",
        "",
        "| Fold | Model | MAE | RMSE | MAE / naive | RMSE / naive | MAPE / naive | MASE / naive | Dir. acc. | Seed RMSE mean ± SD |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics_rows:
        lines.append(
            f"| {row['fold']} | {row['model']} | {row['mae']:.6f} | {row['rmse']:.6f} | "
            f"{row['mae_ratio_to_naive']:.4f} | {row['rmse_ratio_to_naive']:.4f} | "
            f"{row['mape_ratio_to_naive']:.4f} | {row['mase_ratio_to_naive']:.4f} | "
            f"{row['directional_accuracy']:.4f} | "
            f"{row['seed_rmse_mean']:.6f} ± {row['seed_rmse_std']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Hyperparameters were selected using only three expanding inner folds "
            "within the corresponding outer training partition. Each stochastic "
            "candidate used the five protocol seeds. Baselines are copied from the "
            "previous baseline run for comparison; they were not re-fit.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite classical-ML run: {OUTPUT_DIR}")
    required = (SOURCE, PROTOCOL, REQUIREMENTS, DATASET, SNAPSHOT, BASELINE_METRICS)
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("Required data, baseline artifacts, or frozen configuration is missing.")
    source_hash_before = sha256_file(SOURCE)
    if source_hash_before != EXPECTED_SOURCE_HASH:
        raise ValueError("Source data hash differs from the approved development snapshot.")
    if sha256_file(PROTOCOL) != "0f2514448f82b2cd979990631507af876ebfc1a1c43ea90bd66f729da615dde4":
        raise ValueError("Approved protocol changed; refusing to run without an amendment.")
    if sha256_file(REQUIREMENTS) != "432da1a53cc1a115afd38a7b7c0828f0813ca880c4d597e7a7504cc838dd5fb4":
        raise ValueError("Pinned training requirements changed; inspect and freeze before fitting.")

    requirements_hash = sha256_file(REQUIREMENTS)
    config_hash = hashlib.sha256(
        json.dumps(CONFIGS, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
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
        "protocol_sha256": sha256_file(PROTOCOL),
        "requirements_sha256": requirements_hash,
        "config_sha256": config_hash,
        "runner_sha256": sha256_file(Path(__file__)),
        "source_sha256": source_hash_before,
        "source_rows_before_cutoff": 19944,
        "source_file_will_not_be_modified": True,
        "development_snapshot_sha256": sha256_file(SNAPSHOT),
        "primary_track_sha256": sha256_file(DATASET),
        "track": "w12_h1_ohlc",
        "cutoff_exclusive": CUTOFF,
        "folds": 5,
        "inner_folds_per_outer_fold": 3,
        "embargo_dates_per_fold": 1,
        "configs_per_model": 6,
        "seeds_for_stochastic_models": list(SEEDS),
        "models": list(CONFIGS),
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": __import__("scipy").__version__,
            "xgboost": xgboost.__version__,
            "torch": __import__("torch").__version__,
        },
        "installed_packages": {
            dist.metadata["Name"]: dist.version
            for dist in sorted(importlib.metadata.distributions(), key=lambda item: item.metadata["Name"].lower())
            if dist.metadata.get("Name")
        },
        "runtime_estimate": {
            "classic_ml_hours_with_30pct_overhead": 3.36,
            "ann_cnn_hours_with_30pct_overhead_at_100_epoch_cap": 1.47,
            "combined_primary_suite_hours_estimate": 4.83,
            "svr_scaling_assumption": "conservative quadratic in sample count",
            "time_limit_hours": 6,
        },
        "test_labels_or_metrics_read": False,
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with np.load(DATASET, allow_pickle=False) as data:
        x = data["X"].reshape(len(data["X"]), -1).astype(np.float64)
        y = data["y_log_return"]
        base_close = data["base_close"]
        target_close = data["target_close"]
        target_dates = data["target_date"]
        target_timestamps = data["target_timestamp"]
    if np.any(target_dates >= CUTOFF):
        raise ValueError("Primary track contains target labels at or after the cutoff.")

    dates = sorted(set(target_dates.tolist()))
    outer_folds = make_outer_folds(dates)
    with BASELINE_METRICS.open("r", encoding="utf-8-sig", newline="") as stream:
        baseline_rows = list(csv.DictReader(stream))
    if len(outer_folds) != 5:
        raise ValueError("Expected five frozen outer folds.")

    metrics_rows = []
    selection_rows = []
    prediction_rows = []
    fold_rate_rows = []
    for outer in outer_folds:
        train_mask = np.isin(target_dates, outer["train_dates"])
        validation_mask = np.isin(target_dates, outer["validation_dates"])
        embargo_mask = np.isin(target_dates, outer["embargo_dates"])
        counts = (int(train_mask.sum()), int(validation_mask.sum()))
        if counts != EXPECTED_FOLD_COUNTS[outer["fold"] - 1]:
            raise ValueError(f"Outer fold {outer['fold']} primary counts changed: {counts!r}")
        if np.any((train_mask | validation_mask) & embargo_mask) or np.any(train_mask & validation_mask):
            raise ValueError("Outer fold partitions overlap or include embargo targets.")
        if np.any(target_dates[validation_mask] >= CUTOFF):
            raise ValueError("Outer validation reaches the sealed-test cutoff.")

        validation_base = base_close[validation_mask]
        validation_actual = target_close[validation_mask]
        unchanged_count = int(np.sum(validation_actual == validation_base))
        fold_rate_rows.append(
            {
                "fold": outer["fold"],
                "validation_samples": counts[1],
                "unchanged_close_count": unchanged_count,
                "unchanged_close_fraction": unchanged_count / counts[1],
                "naive_zero_error_count": unchanged_count,
                "naive_zero_error_fraction": unchanged_count / counts[1],
            }
        )
        mase_scale = read_fold_mase_scale(set(outer["train_dates"]))
        naive_row = next(
            row for row in baseline_rows
            if int(row["fold"]) == outer["fold"] and row["model"] == "naive_close"
        )
        for model_name in CONFIGS:
            selected, config_scores = select_config(
                model_name,
                x,
                y,
                base_close,
                target_close,
                target_dates,
                outer["train_dates"],
            )
            selection_rows.append(
                {
                    "outer_fold": outer["fold"],
                    "model": model_name,
                    "selected_config_index": selected["config_index"],
                    "selected_config": json.dumps(selected["config"], sort_keys=True),
                    "mean_inner_rmse": selected["mean_inner_rmse"],
                    "all_config_scores": json.dumps(config_scores, sort_keys=True),
                }
            )
            seed_returns = predictions_for_config(
                model_name,
                selected["config"],
                x[train_mask],
                y[train_mask],
                x[validation_mask],
            )
            seed_closes = {
                seed: validation_base * np.exp(predicted_return)
                for seed, predicted_return in seed_returns.items()
            }
            mean_close = np.mean(np.stack(list(seed_closes.values())), axis=0)
            ensemble_metrics = calculate_metrics(
                validation_actual, mean_close, validation_base, mase_scale
            )
            per_seed_metrics = [
                calculate_metrics(validation_actual, predicted, validation_base, mase_scale)
                for predicted in seed_closes.values()
            ]
            row = {
                "fold": outer["fold"],
                "model": model_name,
                "selected_config_index": selected["config_index"],
                "selected_config": json.dumps(selected["config"], sort_keys=True),
                "train_samples": counts[0],
                "validation_samples": counts[1],
                "unchanged_close_fraction": unchanged_count / counts[1],
                "naive_zero_error_fraction": unchanged_count / counts[1],
                "mase_scale_fit_only": mase_scale,
                **ensemble_metrics,
            }
            for metric in ("mae", "rmse", "mape", "mase"):
                row[f"{metric}_ratio_to_naive"] = ensemble_metrics[metric] / float(naive_row[metric])
                seed_values = [item[metric] for item in per_seed_metrics]
                row[f"seed_{metric}_mean"] = float(np.mean(seed_values))
                row[f"seed_{metric}_std"] = (
                    float(np.std(seed_values, ddof=1)) if len(seed_values) > 1 else 0.0
                )
            rmse_seeds = [item["rmse"] for item in per_seed_metrics]
            row["seed_rmse_mean"] = float(np.mean(rmse_seeds))
            row["seed_rmse_std"] = float(np.std(rmse_seeds, ddof=1)) if len(rmse_seeds) > 1 else 0.0
            row["directional_accuracy_minus_50pct"] = ensemble_metrics["directional_accuracy"] - 0.5
            metrics_rows.append(row)

            validation_indices = np.flatnonzero(validation_mask)
            for index, predicted_close in enumerate(mean_close):
                sample_index = validation_indices[index]
                prediction_rows.append(
                    {
                        "fold": outer["fold"],
                        "model": model_name,
                        "seed": "mean",
                        "target_date": target_dates[sample_index],
                        "target_timestamp": target_timestamps[sample_index],
                        "base_close": validation_base[index],
                        "actual_close": validation_actual[index],
                        "predicted_close": predicted_close,
                    }
                )
            for seed, predicted_close in seed_closes.items():
                for index, value in enumerate(predicted_close):
                    sample_index = validation_indices[index]
                    prediction_rows.append(
                        {
                            "fold": outer["fold"],
                            "model": model_name,
                            "seed": seed,
                            "target_date": target_dates[sample_index],
                            "target_timestamp": target_timestamps[sample_index],
                            "base_close": validation_base[index],
                            "actual_close": validation_actual[index],
                            "predicted_close": value,
                        }
                    )

    metric_fields = sorted(
        {
            key
            for row in metrics_rows
            for key in row
            if key not in {"fold", "model", "selected_config_index", "selected_config"}
        }
    )
    write_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        ["fold", "model", "selected_config_index", "selected_config", *metric_fields],
        metrics_rows,
    )
    write_csv(
        OUTPUT_DIR / "inner_selections.csv",
        ["outer_fold", "model", "selected_config_index", "selected_config", "mean_inner_rmse", "all_config_scores"],
        selection_rows,
    )
    write_csv(
        OUTPUT_DIR / "outer_predictions.csv",
        ["fold", "model", "seed", "target_date", "target_timestamp", "base_close", "actual_close", "predicted_close"],
        prediction_rows,
    )
    write_csv(
        OUTPUT_DIR / "fold_price_rates.csv",
        ["fold", "validation_samples", "unchanged_close_count", "unchanged_close_fraction",
         "naive_zero_error_count", "naive_zero_error_fraction"],
        fold_rate_rows,
    )
    (OUTPUT_DIR / "CLASSIC_ML_RESULTS.md").write_text(markdown_report(metrics_rows), encoding="utf-8")

    source_hash_after = sha256_file(SOURCE)
    if source_hash_after != source_hash_before:
        raise RuntimeError("Source file changed during classic-ML training.")
    provenance.update(
        {
            "status": "completed",
            "source_sha256_after_run": source_hash_after,
            "source_unchanged_during_run": True,
            "outer_folds_completed": len(outer_folds),
            "outer_predictions_including_seed_and_mean_rows": len(prediction_rows),
            "test_labels_or_metrics_read": False,
        }
    )
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "status": "completed",
            "run_directory": str(OUTPUT_DIR.relative_to(TASK_DIR)),
            "models": list(CONFIGS),
            "outer_folds": len(outer_folds),
            "metric_rows": len(metrics_rows),
            "prediction_rows": len(prediction_rows),
            "source_sha256": source_hash_after,
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
