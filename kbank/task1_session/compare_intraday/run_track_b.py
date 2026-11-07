"""Run the predeclared two-stage Track B with a folds-1–4-only input."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_dataset import make_outer_folds
from run_baselines import calculate_metrics, read_fold_mase_scale
from run_classic_ml import make_inner_folds
from run_track_a import (
    CUTOFF,
    LOG_FIELDS,
    LOG_PATH,
    REQUIRED_ARRAYS,
    TRACK_A_DATASET,
    assert_fold1_4_only,
    pooled_ratio,
)


ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
TRACK_DIR = RUN_DIR / "track_b_v2"
FOLD_MANIFEST = RUN_DIR / "track_a_folds1_4.json"
STAGE1_PATH = TRACK_DIR / "stage1_gate.json"
RESULT_PATH = TRACK_DIR / "track_b_result.json"
PREDICTIONS_PATH = TRACK_DIR / "outer_predictions.csv"
TRIAL_ID = "B0101"
CLASSIFIER_CONFIG = {"C": 1.0, "max_iter": 1000, "class_weight": None}
MAGNITUDE_CONFIG = {"alpha": 1.0}
THRESHOLDS = (0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75)
MINIMUM_MEAN_AUC = 0.55
STAGE1_ONLY_CONFIG = {
    "stage": "classifier_gate_only",
    "classifier": CLASSIFIER_CONFIG,
    "change_definition": "target_close != base_close",
    "inner_folds": 3,
    "auc_gate": "mean_inner_fold_roc_auc >= 0.55",
    "log_loss_gate": "mean_inner_fold_log_loss < mean prevalence-baseline inner-fold log_loss",
}
FULL_CONFIG = {
    "stage1_classifier": CLASSIFIER_CONFIG,
    "stage2_magnitude_regressor": {
        **MAGNITUDE_CONFIG,
        "target": "signed log return, fit only where close[t+1] != close[t]",
    },
    "hard_decision": "if change_probability >= threshold use stage2 return, else predict close[t]",
    "threshold_grid": THRESHOLDS,
    "threshold_selection": "pooled inner-fold validation squared close-price error",
    "change_definition": "target_close != base_close",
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


def load_folds1_4() -> tuple[dict[str, np.ndarray], dict, list[dict]]:
    if not TRACK_A_DATASET.is_file() or not FOLD_MANIFEST.is_file():
        raise FileNotFoundError("The isolated Track A folds-1–4 development artifact is required.")
    manifest = json.loads(FOLD_MANIFEST.read_text(encoding="utf-8"))
    if manifest["prepared_dataset_sha256"] != sha256_file(TRACK_A_DATASET):
        raise ValueError("The folds-1–4 dataset hash differs from its manifest.")
    with np.load(TRACK_A_DATASET, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in REQUIRED_ARRAYS}
    folds = assert_fold1_4_only(arrays, manifest)
    if [fold["fold"] for fold in folds] != [1, 2, 3, 4]:
        raise AssertionError("Track B must load only outer folds 1-4.")
    return arrays, manifest, folds


def changed_labels(actual_close: np.ndarray, base_close: np.ndarray) -> np.ndarray:
    if actual_close.shape != base_close.shape or actual_close.ndim != 1:
        raise ValueError("Close arrays must be aligned one-dimensional arrays.")
    return actual_close != base_close


def binary_log_loss(labels: np.ndarray, probabilities: np.ndarray) -> float:
    return float(log_loss(labels, probabilities, labels=[0, 1]))


def classifier_gate(
    inner_scores: list[dict[str, float]],
) -> dict:
    if not inner_scores:
        raise ValueError("No inner-validation scores available for the classifier gate.")
    mean_auc = float(np.mean([row["auc"] for row in inner_scores]))
    mean_log_loss = float(np.mean([row["log_loss"] for row in inner_scores]))
    mean_baseline = float(np.mean([row["baseline_log_loss"] for row in inner_scores]))
    auc_pass = mean_auc >= MINIMUM_MEAN_AUC
    log_loss_pass = mean_log_loss < mean_baseline
    return {
        "inner_fold_scores": inner_scores,
        "mean_auc": mean_auc,
        "mean_log_loss": mean_log_loss,
        "mean_prevalence_baseline_log_loss": mean_baseline,
        "auc_threshold": MINIMUM_MEAN_AUC,
        "auc_pass": auc_pass,
        "log_loss_pass": log_loss_pass,
        "passed": auc_pass and log_loss_pass,
    }


def fit_classifier(x: np.ndarray, labels: np.ndarray):
    if x.ndim != 2 or len(x) != len(labels) or not len(x):
        raise ValueError("Classifier fit data must be non-empty and aligned.")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Classifier fit partition must contain both change classes.")
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(**CLASSIFIER_CONFIG, random_state=0),
    )
    classifier.fit(x, labels)
    return classifier


def fit_magnitude(x: np.ndarray, log_return: np.ndarray, labels: np.ndarray):
    changed = labels.astype(bool)
    if not changed.any():
        raise ValueError("No changed rows are available to fit the magnitude stage.")
    model = make_pipeline(StandardScaler(), Ridge(**MAGNITUDE_CONFIG))
    model.fit(x[changed], log_return[changed])
    return model


def inner_stage1_scores(
    outer: dict,
    x: np.ndarray,
    labels: np.ndarray,
    dates: np.ndarray,
) -> list[dict[str, float]]:
    scores = []
    for inner in make_inner_folds(outer["train_dates"]):
        train_mask = np.isin(dates, inner["train_dates"])
        validation_mask = np.isin(dates, inner["validation_dates"])
        embargo_mask = np.isin(dates, inner["embargo_dates"])
        if np.any((train_mask | validation_mask) & embargo_mask):
            raise AssertionError("Inner embargo entered Track B classifier fitting/scoring.")
        if np.any(dates[validation_mask] >= CUTOFF):
            raise AssertionError("Inner classifier validation reached the cutoff.")
        classifier = fit_classifier(x[train_mask], labels[train_mask])
        validation_labels = labels[validation_mask]
        if len(np.unique(validation_labels)) != 2:
            raise ValueError("Inner validation lacks both classes; AUC gate cannot be evaluated.")
        probabilities = classifier.predict_proba(x[validation_mask])[:, 1]
        prevalence = float(np.mean(labels[train_mask]))
        baseline_probability = np.full(len(validation_labels), prevalence)
        scores.append({
            "inner_fold": int(inner["fold"]),
            "auc": float(roc_auc_score(validation_labels, probabilities)),
            "log_loss": binary_log_loss(validation_labels, probabilities),
            "baseline_log_loss": binary_log_loss(validation_labels, baseline_probability),
            "train_change_prevalence": prevalence,
            "validation_samples": int(validation_mask.sum()),
        })
    return scores


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def append_trial_log(
    config: dict,
    commit: str,
    timestamp: str,
    result: dict | None = None,
    failure: str | None = None,
    stage1: dict | None = None,
) -> None:
    if result is None:
        folds_used = [1, 2, 3, 4] if stage1 is not None else []
        rmse = mae = mase = rmse_ratio = mae_ratio = mase_ratio = {}
        full_pass = partial = False
        gate_note = (
            json.dumps(stage1, sort_keys=True) if stage1 is not None else ""
        )
        notes = "Stage 1 gate failed; stage 2 not run. " + gate_note
        if failure:
            notes = f"FAILED: {failure}. Stage1={gate_note}"
    else:
        folds_used = [row["fold"] for row in result["folds"]]
        rmse = {str(row["fold"]): row["rmse"] for row in result["folds"]}
        mae = {str(row["fold"]): row["mae"] for row in result["folds"]}
        mase = {str(row["fold"]): row["mase"] for row in result["folds"]}
        rmse_ratio = {
            str(row["fold"]): row["rmse_ratio_to_naive"] for row in result["folds"]
        }
        mae_ratio = {
            str(row["fold"]): row["mae_ratio_to_naive"] for row in result["folds"]
        }
        mase_ratio = {
            str(row["fold"]): row["mase_ratio_to_naive"] for row in result["folds"]
        }
        full_pass = result["full_pass"]
        partial = result["partial_improvement"]
        notes = (
            f"Stage1={json.dumps(stage1, sort_keys=True)}; "
            f"pooled RMSE/naive={result['pooled_rmse_ratio_to_naive']:.8g}; "
            f"pooled MAE/naive={result['pooled_mae_ratio_to_naive']:.8g}; "
            f"inner-selected threshold by fold={json.dumps(result['thresholds_by_fold'], sort_keys=True)}; "
            f"oracle MAE/naive by fold={json.dumps(result['oracle_mae_ratio_to_naive_by_fold'], sort_keys=True)}"
        )

    row = {
        "id": TRIAL_ID,
        "timestamp": timestamp,
        "track": "B",
        "method": "two_stage_logistic_ridge",
        "config": json.dumps(config, sort_keys=True),
        "folds_used": json.dumps(folds_used),
        "rmse_by_fold": json.dumps(rmse, sort_keys=True),
        "mae_by_fold": json.dumps(mae, sort_keys=True),
        "mase_by_fold": json.dumps(mase, sort_keys=True),
        "rmse_ratio_to_naive_by_fold": json.dumps(rmse_ratio, sort_keys=True),
        "mae_ratio_to_naive_by_fold": json.dumps(mae_ratio, sort_keys=True),
        "mase_ratio_to_naive_by_fold": json.dumps(mase_ratio, sort_keys=True),
        "code_commit_hash": commit,
        "full_pass": str(bool(full_pass)).lower(),
        "partial_improvement": str(bool(partial)).lower(),
        "notes": notes,
    }
    with LOG_PATH.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
        writer.writerow(row)
        stream.flush()


def run_stage1(
    arrays: dict[str, np.ndarray], folds: list[dict]
) -> dict:
    x = arrays["X"].reshape(len(arrays["X"]), -1).astype(np.float64)
    labels = changed_labels(arrays["target_close"], arrays["base_close"]).astype(np.int64)
    dates = arrays["target_date"]
    fold_scores = []
    for outer in folds:
        if int(outer["fold"]) not in (1, 2, 3, 4):
            raise AssertionError("Fold 5 is forbidden in Track B.")
        if np.any(np.isin(dates, outer["validation_dates"]) & (dates >= CUTOFF)):
            raise AssertionError("Stage 1 outer validation reached the cutoff.")
        scores = inner_stage1_scores(outer, x, labels, dates)
        fold_gate = classifier_gate(scores)
        fold_scores.append({
            "outer_fold": int(outer["fold"]),
            **fold_gate,
        })
        print(
            f"stage1 outer_fold={outer['fold']} mean_AUC={fold_gate['mean_auc']:.6f} "
            f"mean_logloss={fold_gate['mean_log_loss']:.6f} "
            f"prevalence_logloss={fold_gate['mean_prevalence_baseline_log_loss']:.6f}",
            flush=True,
        )
    aggregated = classifier_gate([
        score
        for fold in fold_scores
        for score in fold["inner_fold_scores"]
    ])
    return {
        "experiment_id": TRIAL_ID,
        "folds_used": [1, 2, 3, 4],
        "classifier_config": CLASSIFIER_CONFIG,
        "per_outer_fold": fold_scores,
        "aggregate_gate": aggregated,
        "passed": aggregated["passed"],
        "stage2_ran": False,
        "fold5_loaded": False,
        "sealed_test_read": False,
    }


def choose_threshold(
    outer: dict,
    x: np.ndarray,
    log_returns: np.ndarray,
    base: np.ndarray,
    actual: np.ndarray,
    labels: np.ndarray,
    dates: np.ndarray,
) -> tuple[float, dict]:
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for inner in make_inner_folds(outer["train_dates"]):
        train_mask = np.isin(dates, inner["train_dates"])
        validation_mask = np.isin(dates, inner["validation_dates"])
        embargo_mask = np.isin(dates, inner["embargo_dates"])
        if np.any((train_mask | validation_mask) & embargo_mask):
            raise AssertionError("Inner embargo entered Track B threshold selection.")
        classifier = fit_classifier(x[train_mask], labels[train_mask])
        magnitude = fit_magnitude(x[train_mask], log_returns[train_mask], labels[train_mask])
        records.append((
            classifier.predict_proba(x[validation_mask])[:, 1],
            magnitude.predict(x[validation_mask]),
            np.flatnonzero(validation_mask),
        ))

    candidates = []
    for threshold in THRESHOLDS:
        squared_error_sum = 0.0
        sample_count = 0
        for probabilities, predicted_returns, indices in records:
            predicted_close = base[indices].copy()
            use_magnitude = probabilities >= threshold
            predicted_close[use_magnitude] *= np.exp(predicted_returns[use_magnitude])
            squared_error_sum += float(np.square(predicted_close - actual[indices]).sum())
            sample_count += len(indices)
        candidates.append({
            "threshold": threshold,
            "inner_pooled_rmse": float(np.sqrt(squared_error_sum / sample_count)),
        })
    selected = min(candidates, key=lambda row: (row["inner_pooled_rmse"], row["threshold"]))
    return float(selected["threshold"]), {
        "candidates": candidates,
        "selected_threshold": float(selected["threshold"]),
        "selection_metric": "pooled inner-validation close-price RMSE",
    }


def read_v1_ridge_metrics() -> dict[int, dict[str, float]]:
    path = RUN_DIR / "classic_ml_v1" / "fold_metrics.csv"
    result = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "ridge" and int(row["fold"]) in (1, 2, 3, 4):
                result[int(row["fold"])] = {
                    key: float(row[key]) for key in ("mae", "rmse", "mase")
                }
    if set(result) != {1, 2, 3, 4}:
        raise ValueError("Frozen v1 Ridge metrics are incomplete for folds 1-4.")
    return result


def run_stage2(
    arrays: dict[str, np.ndarray],
    folds: list[dict],
    manifest: dict,
) -> dict:
    x = arrays["X"].reshape(len(arrays["X"]), -1).astype(np.float64)
    log_returns = arrays["y_log_return"].astype(np.float64)
    base = arrays["base_close"].astype(np.float64)
    actual = arrays["target_close"].astype(np.float64)
    dates = arrays["target_date"]
    timestamps = arrays["target_timestamp"]
    labels = changed_labels(actual, base).astype(np.int64)
    v1 = read_v1_ridge_metrics()
    fold_rows = []
    predictions_rows = []
    threshold_manifest = {}

    for outer in folds:
        fold_number = int(outer["fold"])
        assert fold_number in (1, 2, 3, 4), "Fold 5 is forbidden in Track B."
        train_mask = np.isin(dates, outer["train_dates"])
        validation_mask = np.isin(dates, outer["validation_dates"])
        embargo_mask = np.isin(dates, outer["embargo_dates"])
        if np.any((train_mask | validation_mask) & embargo_mask):
            raise AssertionError("Outer embargo entered Track B fitting/scoring.")
        if np.any(train_mask & validation_mask) or not train_mask.any() or not validation_mask.any():
            raise ValueError(f"Invalid outer partitions for fold {fold_number}.")
        if np.any(dates[validation_mask] >= CUTOFF):
            raise AssertionError("Track B validation reached sealed-test cutoff.")

        threshold, threshold_info = choose_threshold(
            outer, x, log_returns, base, actual, labels, dates
        )
        threshold_manifest[str(fold_number)] = threshold_info
        classifier = fit_classifier(x[train_mask], labels[train_mask])
        magnitude = fit_magnitude(
            x[train_mask], log_returns[train_mask], labels[train_mask]
        )
        probabilities = classifier.predict_proba(x[validation_mask])[:, 1]
        predicted_returns = magnitude.predict(x[validation_mask])
        validation_base = base[validation_mask]
        validation_actual = actual[validation_mask]

        predicted_close = validation_base.copy()
        use_magnitude = probabilities >= threshold
        predicted_close[use_magnitude] *= np.exp(predicted_returns[use_magnitude])

        oracle_close = validation_base.copy()
        actual_change = labels[validation_mask].astype(bool)
        oracle_close[actual_change] *= np.exp(predicted_returns[actual_change])

        mase_scale = float(manifest["mase_scale_by_fold"][str(fold_number)])
        model_metrics = calculate_metrics(
            validation_actual, predicted_close, validation_base, mase_scale
        )
        naive_metrics = calculate_metrics(
            validation_actual, validation_base, validation_base, mase_scale
        )
        oracle_metrics = calculate_metrics(
            validation_actual, oracle_close, validation_base, mase_scale
        )
        row = {
            "fold": fold_number,
            "validation_samples": int(validation_mask.sum()),
            "change_fraction": float(np.mean(labels[validation_mask])),
            "outer_auc": float(roc_auc_score(labels[validation_mask], probabilities)),
            "outer_log_loss": binary_log_loss(labels[validation_mask], probabilities),
            "threshold_selected_by_inner_cv": threshold,
            "mae": model_metrics["mae"],
            "rmse": model_metrics["rmse"],
            "mase": model_metrics["mase"],
            "mae_ratio_to_naive": model_metrics["mae"] / naive_metrics["mae"],
            "rmse_ratio_to_naive": model_metrics["rmse"] / naive_metrics["rmse"],
            "mase_ratio_to_naive": model_metrics["mase"] / naive_metrics["mase"],
            "mae_ratio_to_v1_ridge": model_metrics["mae"] / v1[fold_number]["mae"],
            "rmse_ratio_to_v1_ridge": model_metrics["rmse"] / v1[fold_number]["rmse"],
            "oracle_mae": oracle_metrics["mae"],
            "oracle_mae_ratio_to_naive": oracle_metrics["mae"] / naive_metrics["mae"],
            "naive_mae_sum": float(np.abs(validation_actual - validation_base).sum()),
            "naive_squared_error_sum": float(np.square(validation_actual - validation_base).sum()),
            "model_mae_sum": float(np.abs(predicted_close - validation_actual).sum()),
            "model_squared_error_sum": float(np.square(predicted_close - validation_actual).sum()),
        }
        fold_rows.append(row)
        indices = np.flatnonzero(validation_mask)
        for local_index, source_index in enumerate(indices):
            predictions_rows.append({
                "fold": fold_number,
                "target_date": str(dates[source_index]),
                "target_timestamp": str(timestamps[source_index]),
                "actual_close": float(actual[source_index]),
                "base_close": float(base[source_index]),
                "change_probability": float(probabilities[local_index]),
                "threshold": threshold,
                "predicted_return": float(predicted_returns[local_index]),
                "predicted_close": float(predicted_close[local_index]),
                "oracle_close": float(oracle_close[local_index]),
            })
        print(
            f"stage2 fold={fold_number} threshold={threshold:.2f} "
            f"RMSE={row['rmse']:.6f} MAE={row['mae']:.6f} "
            f"oracle_MAE/naive={row['oracle_mae_ratio_to_naive']:.6f}",
            flush=True,
        )

    rmse_ratio = pooled_ratio([
        {
            "validation_samples": row["validation_samples"],
            "naive_rmse_sum": row["naive_squared_error_sum"],
            "model_rmse_sum": row["model_squared_error_sum"],
        }
        for row in fold_rows
    ], "rmse")
    mae_ratio = pooled_ratio([
        {
            "validation_samples": row["validation_samples"],
            "naive_mae_sum": row["naive_mae_sum"],
            "model_mae_sum": row["model_mae_sum"],
        }
        for row in fold_rows
    ], "mae")
    rmse_wins = sum(row["rmse_ratio_to_naive"] < 1 for row in fold_rows)
    full_pass = rmse_ratio <= 0.88 and mae_ratio <= 1.05 and rmse_wins == 4
    partial = not full_pass and mae_ratio <= 1.06 and rmse_ratio <= 0.90
    return {
        "folds": fold_rows,
        "thresholds_by_fold": threshold_manifest,
        "pooled_rmse_ratio_to_naive": rmse_ratio,
        "pooled_mae_ratio_to_naive": mae_ratio,
        "oracle_mae_ratio_to_naive_by_fold": {
            str(row["fold"]): row["oracle_mae_ratio_to_naive"] for row in fold_rows
        },
        "full_pass": full_pass,
        "partial_improvement": partial,
        "rmse_wins": rmse_wins,
        "predictions": predictions_rows,
    }


def main() -> int:
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    if RESULT_PATH.exists() or STAGE1_PATH.exists() or LOG_PATH.read_text(
        encoding="utf-8-sig"
    ).count(TRIAL_ID + ","):
        raise FileExistsError("Track B0101 already has an artifact/log entry; refusing rerun.")

    with LOG_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) >= 30:
        raise RuntimeError("The v2 experiment budget is already exhausted.")
    if any(row["id"] == TRIAL_ID for row in rows):
        raise FileExistsError("B0101 is already present in the append-only experiment log.")

    arrays, manifest, folds = load_folds1_4()
    commit = current_commit()
    timestamp = datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(timespec="seconds")
    stage1 = None
    try:
        stage1 = run_stage1(arrays, folds)
        write_json(STAGE1_PATH, stage1)
        print(
            f"STAGE1_GATE passed={stage1['passed']} "
            f"mean_AUC={stage1['aggregate_gate']['mean_auc']:.6f} "
            f"mean_logloss={stage1['aggregate_gate']['mean_log_loss']:.6f} "
            f"baseline_logloss={stage1['aggregate_gate']['mean_prevalence_baseline_log_loss']:.6f}",
            flush=True,
        )
        if not stage1["passed"]:
            append_trial_log(
                STAGE1_ONLY_CONFIG,
                commit,
                timestamp,
                stage1=stage1,
            )
            result = {
                "experiment_id": TRIAL_ID,
                "status": "stage1_gate_failed",
                "stage1": stage1,
                "stage2_ran": False,
                "oracle": "not computed because stage-1 stop gate failed",
                "fold5_loaded": False,
                "sealed_test_read": False,
            }
            write_json(RESULT_PATH, result)
            return 0

        result = run_stage2(arrays, folds, manifest)
        stage1["stage2_ran"] = True
        result = {
            "experiment_id": TRIAL_ID,
            "status": "completed",
            "config": FULL_CONFIG,
            "stage1": stage1,
            **result,
            "fold5_loaded": False,
            "sealed_test_read": False,
            "v1_reference": "frozen v1 Ridge on matching outer folds",
        }
        write_json(RESULT_PATH, {key: value for key, value in result.items() if key != "predictions"})
        with PREDICTIONS_PATH.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result["predictions"][0]))
            writer.writeheader()
            writer.writerows(result["predictions"])
        append_trial_log(
            FULL_CONFIG,
            commit,
            timestamp,
            result=result,
            stage1=stage1,
        )
        return 0
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        write_json(TRACK_DIR / "failure.json", {
            "experiment_id": TRIAL_ID,
            "failure": failure,
            "stage1": stage1,
            "fold5_loaded": False,
            "sealed_test_read": False,
        })
        append_trial_log(
            FULL_CONFIG if stage1 and stage1["passed"] else STAGE1_ONLY_CONFIG,
            commit,
            timestamp,
            failure=failure,
            stage1=stage1,
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
