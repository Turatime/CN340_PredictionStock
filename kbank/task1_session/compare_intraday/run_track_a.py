"""Run the predeclared robust-loss Track A using development folds 1-4 only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import numpy as np
import torch
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from build_dataset import make_outer_folds
from run_baselines import calculate_metrics, read_fold_mase_scale
from run_classic_ml import make_inner_folds
from run_neural import (
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    PATIENCE,
    make_model,
    model_input,
    normalize_partitions,
    validation_close_predictions,
)


ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
COMPARE_DIR = Path(__file__).resolve().parent
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
SOURCE_DATASET = RUN_DIR / "w12_h1_ohlc.npz"
TRACK_A_DATASET = RUN_DIR / "w12_h1_ohlc_track_a_folds1_4.npz"
FOLD_MANIFEST = RUN_DIR / "track_a_folds1_4.json"
OUTPUT_DIR = RUN_DIR / "track_a_v2"
LOG_PATH = COMPARE_DIR / "experiment_log.csv"
CUTOFF = "2026-10-21"
SEEDS = (0, 1, 2, 3, 4)
DELTA = 1.0
TRACK_A_CONFIGS = {
    "huber_regressor": [
        {"epsilon": 1.35, "alpha": 0.0001, "max_iter": 1000, "tol": 1e-5},
        {"epsilon": 1.75, "alpha": 0.0001, "max_iter": 1000, "tol": 1e-5},
    ],
    "ann_huber": [
        {"hidden_width": 16, "dropout": 0.0, "weight_decay": 0.0001, "delta": DELTA},
        {"hidden_width": 16, "dropout": 0.1, "weight_decay": 0.001, "delta": DELTA},
    ],
    "cnn_huber": [
        {"channels": 8, "kernel": 3, "dropout": 0.0, "weight_decay": 0.0001, "delta": DELTA},
        {"channels": 8, "kernel": 5, "dropout": 0.1, "weight_decay": 0.001, "delta": DELTA},
    ],
}
LOG_FIELDS = [
    "id",
    "timestamp",
    "track",
    "method",
    "config",
    "folds_used",
    "rmse_by_fold",
    "mae_by_fold",
    "mase_by_fold",
    "rmse_ratio_to_naive_by_fold",
    "mae_ratio_to_naive_by_fold",
    "mase_ratio_to_naive_by_fold",
    "code_commit_hash",
    "full_pass",
    "partial_improvement",
    "notes",
]
REQUIRED_ARRAYS = (
    "X",
    "y_log_return",
    "base_close",
    "target_close",
    "target_date",
    "target_timestamp",
)
V1_REFERENCE = {
    "huber_regressor": ("classic_ml_v1", "ridge"),
    "ann_huber": ("neural_v1", "ann"),
    "cnn_huber": ("neural_v1", "cnn"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def prepare_folds1_4() -> None:
    if TRACK_A_DATASET.exists() or FOLD_MANIFEST.exists():
        raise FileExistsError("Refusing to overwrite the prepared Track A folds 1-4 data.")
    if not SOURCE_DATASET.is_file():
        raise FileNotFoundError(f"Missing primary development dataset: {SOURCE_DATASET}")

    with np.load(SOURCE_DATASET, allow_pickle=False) as source:
        full_dates = source["target_date"]
        source_folds = make_outer_folds(sorted(set(full_dates.tolist())))
        if len(source_folds) != 5:
            raise ValueError("Expected five source outer folds.")
        permitted_folds = source_folds[:4]
        permitted_dates = sorted({
            date
            for fold in permitted_folds
            for date in fold["train_dates"] + fold["validation_dates"]
        })
        fold5_validation_dates = set(source_folds[4]["validation_dates"])
        keep = np.isin(full_dates, permitted_dates)
        if not keep.any() or np.any(np.isin(full_dates[keep], list(fold5_validation_dates))):
            raise AssertionError("Fold-5 validation samples entered the Track A data artifact.")
        restricted = {
            key: source[key][keep]
            for key in REQUIRED_ARRAYS
        }

    if np.any(restricted["target_date"] >= CUTOFF):
        raise ValueError("Track A preparation encountered data at/after the cutoff.")
    np.savez_compressed(TRACK_A_DATASET, **restricted)
    v1_reference = {}
    metric_sources = (
        ("classic_ml_v1", "ridge", RUN_DIR / "classic_ml_v1" / "fold_metrics.csv"),
        ("neural_v1", "ann", RUN_DIR / "neural_v1" / "ann_fold_metrics.csv"),
        ("neural_v1", "cnn", RUN_DIR / "neural_v1" / "cnn_fold_metrics.csv"),
    )
    for family, model, path in metric_sources:
        if not path.is_file():
            raise FileNotFoundError(f"Missing v1 reference metrics: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                fold_number = int(row["fold"])
                if fold_number in (1, 2, 3, 4) and row.get("model") == model:
                    v1_reference[f"{fold_number}:{family}:{model}"] = {
                        "mae": float(row["mae"]),
                        "rmse": float(row["rmse"]),
                        "mase": float(row["mase"]),
                    }
    mase_scale_by_fold = {
        str(fold["fold"]): read_fold_mase_scale(set(fold["train_dates"]))
        for fold in permitted_folds
    }

    manifest = {
        "track": "A",
        "track_name": "w12_h1_ohlc",
        "source_dataset_sha256": sha256_file(SOURCE_DATASET),
        "prepared_dataset_sha256": sha256_file(TRACK_A_DATASET),
        "cutoff_exclusive": CUTOFF,
        "included_sample_count": int(len(restricted["target_date"])),
        "included_dates": sorted(set(restricted["target_date"].tolist())),
        "outer_folds": permitted_folds,
        "fold5_validation_samples_in_prepared_dataset": 0,
        "mase_scale_by_fold": mase_scale_by_fold,
        "v1_reference_metrics_folds1_4": v1_reference,
    }
    FOLD_MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Prepared {manifest['included_sample_count']} samples for folds 1-4 only; "
        "fold-5 validation rows excluded."
    )


def assert_fold1_4_only(
    arrays: dict[str, np.ndarray], manifest: dict
) -> list[dict]:
    folds = manifest.get("outer_folds", [])
    assert [int(fold["fold"]) for fold in folds] == [1, 2, 3, 4], (
        "Tuning manifest must contain folds 1-4 only."
    )
    assert manifest.get("fold5_validation_samples_in_prepared_dataset") == 0
    assert len(arrays["target_date"]) == manifest.get("included_sample_count")
    dates = set(arrays["target_date"].tolist())
    allowed_dates = set(manifest.get("included_dates", []))
    assert dates == allowed_dates, "Prepared sample dates differ from the fold-1–4 manifest."
    assert not np.any(arrays["target_date"] >= CUTOFF), "Cutoff data entered Track A."
    fold5_dates = set(manifest.get("fold5_validation_dates", []))
    assert not dates.intersection(fold5_dates), "Fold-5 validation dates entered tuning."
    assert len(folds) == 4, "Fold 5 must not be loaded into the tuning process."
    return folds


def train_huber_regressor(
    config: dict, x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray
) -> np.ndarray:
    estimator = HuberRegressor(**config)
    model = make_pipeline(StandardScaler(), estimator)
    model.fit(x_train.reshape(len(x_train), -1), y_train)
    prediction = np.asarray(
        model.predict(x_eval.reshape(len(x_eval), -1)), dtype=np.float64
    )
    if not np.isfinite(prediction).all():
        raise ValueError("HuberRegressor produced non-finite log-return predictions.")
    return prediction


def _fit_neural(
    family: str,
    config: dict,
    seed: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    base_eval: np.ndarray,
    epochs: int | None,
    validation_actual: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float | None]:
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x_fit, y_fit, x_val, target_mean, target_scale = normalize_partitions(
        x_train, y_train, x_eval
    )
    model = make_model(family, config, x_train.shape[1], x_train.shape[2])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=config["weight_decay"]
    )
    loss_fn = nn.HuberLoss(delta=float(config["delta"]))

    if epochs is None:
        if validation_actual is None:
            raise ValueError("Early stopping requires inner-validation labels.")
        best_rmse = float("inf")
        best_epoch = 0
        best_state = None
        stale = 0
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            permutation = torch.randperm(len(x_fit), generator=generator)
            for start in range(0, len(permutation), BATCH_SIZE):
                indices = permutation[start : start + BATCH_SIZE]
                optimizer.zero_grad(set_to_none=True)
                prediction = model(model_input(family, x_fit[indices])).reshape(-1)
                loss = loss_fn(prediction, y_fit[indices])
                loss.backward()
                optimizer.step()

            validation_prediction = validation_close_predictions(
                family, model, x_val, base_eval, target_mean, target_scale
            )
            rmse = float(np.sqrt(np.mean((validation_prediction - validation_actual) ** 2)))
            if rmse < best_rmse - 1e-12:
                best_rmse = rmse
                best_epoch = epoch
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        if best_state is None:
            raise RuntimeError(f"{family} failed to produce an inner-validation checkpoint.")
        model.load_state_dict(best_state)
        prediction = validation_close_predictions(
            family, model, x_val, base_eval, target_mean, target_scale
        )
        return prediction, best_epoch, best_rmse

    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(len(x_fit), generator=generator)
        for start in range(0, len(permutation), BATCH_SIZE):
            indices = permutation[start : start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(model_input(family, x_fit[indices])).reshape(-1)
            loss = loss_fn(prediction, y_fit[indices])
            loss.backward()
            optimizer.step()
    prediction = validation_close_predictions(
        family, model, x_val, base_eval, target_mean, target_scale
    )
    return prediction, epochs, None


def pooled_ratio(rows: list[dict], metric: str) -> float:
    actual_count = sum(row["validation_samples"] for row in rows)
    numerator = sum(row[f"naive_{metric}_sum"] for row in rows)
    denominator = sum(row[f"model_{metric}_sum"] for row in rows)
    if actual_count <= 0 or numerator <= 0:
        raise ValueError("Cannot calculate a pooled metric ratio from empty/zero errors.")
    ratio = (denominator / actual_count) / (numerator / actual_count)
    return float(np.sqrt(ratio) if metric == "rmse" else ratio)


def run_trial(
    method: str,
    config: dict,
    arrays: dict[str, np.ndarray],
    folds: list[dict],
    manifest: dict,
    progress: dict,
) -> dict:
    x = arrays["X"]
    y = arrays["y_log_return"]
    base = arrays["base_close"]
    actual = arrays["target_close"]
    dates = arrays["target_date"]
    timestamps = arrays["target_timestamp"]
    family, model_name = V1_REFERENCE[method]
    inner_scores = []
    fold_rows = []
    prediction_rows = []

    for outer in folds:
        fold_number = int(outer["fold"])
        assert fold_number in (1, 2, 3, 4), "Fold 5 is not permitted in Track A."
        train_mask = np.isin(dates, outer["train_dates"])
        validation_mask = np.isin(dates, outer["validation_dates"])
        embargo_mask = np.isin(dates, outer["embargo_dates"])
        if np.any((train_mask | validation_mask) & embargo_mask):
            raise AssertionError(f"Embargo samples entered fold {fold_number}.")
        if np.any(train_mask & validation_mask) or not train_mask.any() or not validation_mask.any():
            raise ValueError(f"Invalid outer-fold partitions for fold {fold_number}.")
        if np.any(dates[validation_mask] >= CUTOFF):
            raise AssertionError(f"Fold {fold_number} reached the sealed-test cutoff.")

        inner_epochs = []
        fold_inner_scores = []
        for inner in make_inner_folds(outer["train_dates"]):
            inner_train = np.isin(dates, inner["train_dates"])
            inner_validation = np.isin(dates, inner["validation_dates"])
            inner_embargo = np.isin(dates, inner["embargo_dates"])
            if np.any((inner_train | inner_validation) & inner_embargo):
                raise AssertionError("Inner embargo entered a fit or validation partition.")
            if np.any(dates[inner_validation] >= CUTOFF):
                raise AssertionError("Inner validation reached the cutoff.")

            if method == "huber_regressor":
                predicted_return = train_huber_regressor(
                    config, x[inner_train], y[inner_train], x[inner_validation]
                )
                inner_prediction = base[inner_validation] * np.exp(predicted_return)
                inner_epoch_values = []
            else:
                family_name = "ann" if method == "ann_huber" else "cnn"
                seed_predictions = []
                inner_epoch_values = []
                for seed in SEEDS:
                    prediction, best_epoch, _ = _fit_neural(
                        family_name,
                        config,
                        seed,
                        x[inner_train],
                        y[inner_train],
                        x[inner_validation],
                        base[inner_validation],
                        epochs=None,
                        validation_actual=actual[inner_validation],
                    )
                    seed_predictions.append(prediction)
                    inner_epoch_values.append(best_epoch)
                inner_prediction = np.mean(np.stack(seed_predictions), axis=0)
            inner_rmse = float(
                np.sqrt(np.mean((inner_prediction - actual[inner_validation]) ** 2))
            )
            inner_scores.append(inner_rmse)
            fold_inner_scores.append(inner_rmse)
            inner_epochs.extend(inner_epoch_values)

        if method == "huber_regressor":
            predicted_return = train_huber_regressor(
                config, x[train_mask], y[train_mask], x[validation_mask]
            )
            mean_prediction = base[validation_mask] * np.exp(predicted_return)
            seed_predictions = {0: mean_prediction}
            selected_epochs = None
        else:
            family_name = "ann" if method == "ann_huber" else "cnn"
            selected_epochs = max(1, int(median(inner_epochs)))
            seed_predictions = {}
            for seed in SEEDS:
                prediction, _, _ = _fit_neural(
                    family_name,
                    config,
                    seed,
                    x[train_mask],
                    y[train_mask],
                    x[validation_mask],
                    base[validation_mask],
                    epochs=selected_epochs,
                )
                seed_predictions[seed] = prediction
            mean_prediction = np.mean(np.stack(list(seed_predictions.values())), axis=0)

        actual_fold = actual[validation_mask]
        base_fold = base[validation_mask]
        mase_scale = float(manifest["mase_scale_by_fold"][str(fold_number)])
        metrics = calculate_metrics(actual_fold, mean_prediction, base_fold, mase_scale)
        naive_metrics = calculate_metrics(actual_fold, base_fold, base_fold, mase_scale)
        v1 = manifest["v1_reference_metrics_folds1_4"][
            f"{fold_number}:{family}:{model_name}"
        ]
        row = {
            "fold": fold_number,
            "validation_samples": int(validation_mask.sum()),
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "mase": metrics["mase"],
            "mae_ratio_to_naive": metrics["mae"] / naive_metrics["mae"],
            "rmse_ratio_to_naive": metrics["rmse"] / naive_metrics["rmse"],
            "mase_ratio_to_naive": metrics["mase"] / naive_metrics["mase"],
            "mae_ratio_to_v1": metrics["mae"] / v1["mae"],
            "rmse_ratio_to_v1": metrics["rmse"] / v1["rmse"],
            "mase_ratio_to_v1": metrics["mase"] / v1["mase"],
            "naive_mae_sum": float(np.abs(actual_fold - base_fold).sum()),
            "naive_rmse_sum": float(np.square(actual_fold - base_fold).sum()),
            "model_mae_sum": float(np.abs(mean_prediction - actual_fold).sum()),
            "model_rmse_sum": float(np.square(mean_prediction - actual_fold).sum()),
            "inner_mean_rmse": float(np.mean(fold_inner_scores)),
            "epochs_from_inner_validation": selected_epochs,
            "seed_count": len(seed_predictions),
        }
        fold_rows.append(row)
        progress["fold_rows"] = fold_rows
        for index, predicted_close in zip(np.flatnonzero(validation_mask), mean_prediction):
            prediction_rows.append({
                "fold": fold_number,
                "target_date": str(dates[index]),
                "target_timestamp": str(timestamps[index]),
                "actual_close": float(actual[index]),
                "base_close": float(base[index]),
                "predicted_close": float(predicted_close),
            })
        progress["prediction_rows"] = prediction_rows
        print(
            f"{method} fold={fold_number} inner_RMSE={row['inner_mean_rmse']:.6f} "
            f"outer_RMSE={row['rmse']:.6f} outer_MAE={row['mae']:.6f}",
            flush=True,
        )

    rmse_ratio = pooled_ratio(fold_rows, "rmse")
    mae_ratio = pooled_ratio(fold_rows, "mae")
    rmse_wins = sum(row["rmse_ratio_to_naive"] < 1.0 for row in fold_rows)
    full_pass = rmse_ratio <= 0.88 and mae_ratio <= 1.05 and rmse_wins == 4
    partial = not full_pass and mae_ratio <= 1.06 and rmse_ratio <= 0.90
    return {
        "method": method,
        "config": config,
        "inner_cv_mean_rmse": float(np.mean(inner_scores)),
        "folds": fold_rows,
        "predictions": prediction_rows,
        "pooled_rmse_ratio_to_naive": rmse_ratio,
        "pooled_mae_ratio_to_naive": mae_ratio,
        "rmse_wins": rmse_wins,
        "full_pass": full_pass,
        "partial_improvement": partial,
    }


def append_experiment_log(result_row: dict) -> None:
    with LOG_PATH.open("a", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=LOG_FIELDS).writerow(result_row)
        stream.flush()


def trial_log_row(
    trial_id: str,
    method: str,
    config: dict,
    commit: str,
    timestamp: str,
    result: dict | None = None,
    failure: str | None = None,
    partial_folds: list[dict] | None = None,
) -> dict:
    folds = result["folds"] if result is not None else (partial_folds or [])
    fold_map = lambda key: json.dumps({
        str(row["fold"]): row[key] for row in folds
    })
    if result is None:
        notes = f"FAILED: {failure or 'incomplete run'}"
        full_pass = False
        partial_improvement = False
    else:
        notes = (
            f"Inner-CV mean RMSE={result['inner_cv_mean_rmse']:.12g}; "
            "selected_by_inner_cv_only=true; "
            f"pooled ratios naive RMSE={result['pooled_rmse_ratio_to_naive']:.8g}, "
            f"MAE={result['pooled_mae_ratio_to_naive']:.8g}; "
            f"fold RMSE wins={result['rmse_wins']}/4."
        )
        full_pass = bool(result["full_pass"])
        partial_improvement = bool(result["partial_improvement"])
    return {
        "id": trial_id,
        "timestamp": timestamp,
        "track": "A",
        "method": method,
        "config": json.dumps(config, sort_keys=True),
        "folds_used": json.dumps([row["fold"] for row in folds]),
        "rmse_by_fold": fold_map("rmse"),
        "mae_by_fold": fold_map("mae"),
        "mase_by_fold": fold_map("mase"),
        "rmse_ratio_to_naive_by_fold": fold_map("rmse_ratio_to_naive"),
        "mae_ratio_to_naive_by_fold": fold_map("mae_ratio_to_naive"),
        "mase_ratio_to_naive_by_fold": fold_map("mase_ratio_to_naive"),
        "code_commit_hash": result.get("code_commit_hash", commit) if result else commit,
        "full_pass": str(full_pass).lower(),
        "partial_improvement": str(partial_improvement).lower(),
        "notes": notes,
    }


def write_trial_artifacts(trial_id: str, result: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{trial_id}.json").write_text(
        json.dumps(
            {key: value for key, value in result.items() if key != "predictions"},
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    predictions = result.get("predictions", [])
    if predictions:
        path = OUTPUT_DIR / f"{trial_id}_predictions.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-folds-1-4", action="store_true")
    args = parser.parse_args()
    if args.prepare_folds_1_4:
        prepare_folds1_4()
        return 0

    if not all(path.is_file() for path in (TRACK_A_DATASET, FOLD_MANIFEST, LOG_PATH)):
        raise FileNotFoundError("Prepare Track A fold-1–4 data before running experiments.")
    if not (RUN_DIR / "provenance.json").is_file():
        raise FileNotFoundError("Missing primary development provenance.")
    with np.load(TRACK_A_DATASET, allow_pickle=False) as source:
        arrays = {key: source[key] for key in REQUIRED_ARRAYS}
    manifest = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
    folds = assert_fold1_4_only(arrays, manifest)
    if manifest["prepared_dataset_sha256"] != sha256_file(TRACK_A_DATASET):
        raise ValueError("Prepared Track A dataset hash differs from its manifest.")

    with LOG_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != LOG_FIELDS:
            raise ValueError("Experiment log columns differ from the approved schema.")
        existing_rows = list(reader)
    existing_by_id = {row["id"]: row for row in existing_rows}
    if len(existing_by_id) != len(existing_rows):
        raise ValueError("Experiment log contains duplicate trial IDs.")
    experiment_specs = [
        (f"A{index:02d}{config_index:02d}", method, config)
        for index, (method, configs) in enumerate(TRACK_A_CONFIGS.items(), start=1)
        for config_index, config in enumerate(configs, start=1)
    ]
    unlogged_specs = [spec for spec in experiment_specs if spec[0] not in existing_by_id]
    experiment_count = len(experiment_specs)
    if len(existing_rows) + len(unlogged_specs) > 30:
        raise RuntimeError("Track A would exceed the 30-experiment total budget.")

    torch.set_num_threads(1)
    commit = current_commit()
    completed_results = []
    for trial_id, method, config in experiment_specs:
        trial_path = OUTPUT_DIR / f"{trial_id}.json"
        prediction_path = OUTPUT_DIR / f"{trial_id}_predictions.csv"
        failure_path = OUTPUT_DIR / f"{trial_id}_failure.txt"
        if trial_id in existing_by_id:
            if trial_path.is_file():
                completed_results.append(json.loads(trial_path.read_text(encoding="utf-8")))
            continue

        if trial_path.is_file():
            result = json.loads(trial_path.read_text(encoding="utf-8"))
            if trial_id == "A0101":
                result["code_commit_hash"] = "3562375233e4d1daa2af0a3358b9949bd61b7e8f"
            completed_results.append(result)
            note = "Recovered persisted completed result after logger error; experiment was not rerun."
            recovered = {
                **result,
                "inner_cv_mean_rmse": result["inner_cv_mean_rmse"],
            }
            row = trial_log_row(
                trial_id,
                method,
                config,
                commit,
                datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(timespec="seconds"),
                recovered,
            )
            row["notes"] = f"{row['notes']} {note}"
            append_experiment_log(row)
            existing_by_id[trial_id] = row
            print(f"Recovered and logged {trial_id} without rerunning.", flush=True)
            continue

        if failure_path.is_file():
            failure = failure_path.read_text(encoding="utf-8").strip()
            row = trial_log_row(
                trial_id,
                method,
                config,
                commit,
                datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(timespec="seconds"),
                failure=failure,
            )
            append_experiment_log(row)
            existing_by_id[trial_id] = row
            print(f"Recovered failure record for {trial_id}.", flush=True)
            continue

        progress: dict = {"fold_rows": [], "prediction_rows": []}
        try:
            result = run_trial(method, config, arrays, folds, manifest, progress)
            result["code_commit_hash"] = commit
            write_trial_artifacts(trial_id, result)
            completed_results.append(result)
            log_row = trial_log_row(
                trial_id,
                method,
                config,
                commit,
                datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(timespec="seconds"),
                result,
            )
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            failure_path.write_text(f"{failure}\n", encoding="utf-8")
            log_row = trial_log_row(
                trial_id,
                method,
                config,
                commit,
                datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(timespec="seconds"),
                failure=failure,
                partial_folds=progress["fold_rows"],
            )
            print(f"{trial_id} FAILED: {failure}", flush=True)
        append_experiment_log(log_row)
        existing_by_id[trial_id] = log_row
        print(f"Logged {trial_id} to experiment_log.csv", flush=True)

    selected = {}
    for method in TRACK_A_CONFIGS:
        candidates = [result for result in completed_results if result["method"] == method]
        if candidates:
            selected[method] = min(
                candidates,
                key=lambda result: (result["inner_cv_mean_rmse"], json.dumps(result["config"], sort_keys=True)),
            )
    summary = {
        "track": "A",
        "selection_rule": "Lowest mean inner-validation RMSE across outer folds 1-4; outer validation not used for config selection.",
        "fold5_loaded_into_tuning_process": False,
        "experiments_counted": experiment_count,
        "selected_by_inner_cv": {
            method: {
                "config": result["config"],
                "inner_cv_mean_rmse": result["inner_cv_mean_rmse"],
                "folds": result["folds"],
                "full_pass": result["full_pass"],
                "partial_improvement": result["partial_improvement"],
            }
            for method, result in selected.items()
        },
        "failed_trials": experiment_count - len(completed_results),
        "sealed_test_read": False,
    }
    (OUTPUT_DIR / "track_a_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if len(completed_results) == experiment_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
