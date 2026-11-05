"""Run the explicitly approved, one-time sealed test for the frozen W12/h1 track."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from build_dataset import Bar

ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
SOURCE = ROOT / "data" / "KBANK_5m.csv"
PROTOCOL = Path(__file__).resolve().with_name("PROTOCOL.md")
FREEZE_MANIFEST = Path(__file__).resolve().with_name("sealed_test_primary_w12_h1.json")
OUTPUT_DIR = RUN_DIR / "sealed_test_w12_h1_v1"
CUTOFF = "2026-10-21"
BOOTSTRAP_REPLICATES = 10_000
BLOCK_DAYS = 2
BOOTSTRAP_SEED = 271828
EXPECTED_SOURCE_HASH = "5308e4b9f598a194de65198cde33d15e4833b6a893d12ba66203dafa41c1e1e8"
EXPECTED_DATE_ROWS = {
    "2026-10-21": 63,
    "2026-10-22": 63,
    "2026-10-26": 63,
    "2026-10-27": 63,
    "2026-10-28": 63,
}
EXPECTED_TEST_SAMPLES = 190
FROZEN_MODELS = {
    "naive_close": {"family": "baseline", "config": {"prediction": "close_t"}},
    "moving_average_3": {
        "family": "baseline",
        "config": {"prediction": "mean_of_last_3_observed_closes_in_window"},
    },
    "ridge": {
        "family": "classic_ml",
        "config": {"alpha": 10},
        "seed": 0,
        "inner_validation_mean_rmse": 0.5693604996717571,
    },
    "ann": {
        "family": "ann",
        "config": {"hidden_width": 64, "dropout": 0.1, "weight_decay": 0.001},
        "epochs": 18,
        "seeds": (0, 1, 2, 3, 4),
        "inner_validation_mean_rmse": 0.5669055453398691,
    },
    "cnn": {
        "family": "cnn",
        "config": {"channels": 16, "kernel": 5, "dropout": 0.1, "weight_decay": 0.0001},
        "epochs": 79,
        "seeds": (0, 1, 2, 3, 4),
        "inner_validation_mean_rmse": 0.5752432056671292,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def verify_freeze_gate(freeze_commit: str) -> dict:
    if len(freeze_commit) != 40 or any(char not in "0123456789abcdef" for char in freeze_commit):
        raise ValueError("--freeze-commit must be a full lowercase 40-character commit hash.")
    if git_output("rev-parse", "HEAD") != freeze_commit:
        raise RuntimeError("HEAD differs from --freeze-commit; refusing sealed-test access.")
    if git_output("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked worktree is not clean; refusing sealed-test access.")
    for path in (
        "kbank/task1_session/compare_intraday/PROTOCOL.md",
        "kbank/task1_session/compare_intraday/sealed_test_primary_w12_h1.json",
        "kbank/task1_session/compare_intraday/run_sealed_test_primary.py",
    ):
        subprocess.check_call(
            ["git", "cat-file", "-e", f"{freeze_commit}:{path}"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
        )

    manifest = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    if manifest["status"] != "frozen_not_run" or manifest["track"] != "w12_h1_ohlc":
        raise ValueError("Freeze manifest is not the expected frozen primary track.")
    if manifest["cutoff_exclusive"] != CUTOFF:
        raise ValueError("Freeze manifest cutoff differs from the immutable cutoff.")
    if manifest["models"] != [
        {
            "name": name,
            "family": FROZEN_MODELS[name]["family"],
            **({"selected_outer_fold": 5, "selected_config_index": index}
               if name in {"ridge", "ann", "cnn"} else {}),
            "config": FROZEN_MODELS[name]["config"],
            **({"random_seed": FROZEN_MODELS[name]["seed"]} if name == "ridge" else {}),
            **({"inner_validation_mean_rmse": FROZEN_MODELS[name]["inner_validation_mean_rmse"]}
               if name in {"ridge", "ann", "cnn"} else {}),
            **({"refit_epochs": FROZEN_MODELS[name]["epochs"], "seeds": list(FROZEN_MODELS[name]["seeds"])}
               if name in {"ann", "cnn"} else {}),
        }
        for name, index in (
            ("naive_close", None),
            ("moving_average_3", None),
            ("ridge", 5),
            ("ann", 5),
            ("cnn", 4),
        )
    ]:
        raise ValueError("Runner model grid differs from the committed freeze manifest.")

    if sha256_file(PROTOCOL) != manifest["protocol_sha256"]:
        raise ValueError("Committed protocol hash differs from the freeze manifest.")
    if manifest["development_source_sha256"] != EXPECTED_SOURCE_HASH:
        raise ValueError("Development source hash differs from the frozen source.")
    requirements_path = TASK_DIR / "requirements-training.txt"
    if sha256_file(requirements_path) != manifest["requirements_training_sha256"]:
        raise ValueError("Training requirements hash differs from the frozen manifest.")
    for package, version in manifest["training_environment"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"Training package version differs from freeze: {package}.")

    selection_files = {
        "classic_selections_sha256": RUN_DIR / "classic_ml_v1" / "inner_selections.csv",
        "ann_selections_sha256": RUN_DIR / "neural_v1" / "ann_inner_selections.csv",
        "cnn_selections_sha256": RUN_DIR / "neural_v1" / "cnn_inner_selections.csv",
    }
    for key, path in selection_files.items():
        if sha256_file(path) != manifest["selection_source"][key]:
            raise ValueError(f"Frozen inner-selection artifact changed: {path.name}")
    if sha256_file(RUN_DIR / "KBANK_5m_pre_cutoff.csv") != manifest["development_snapshot_sha256"]:
        raise ValueError("Frozen development snapshot hash changed.")
    if sha256_file(RUN_DIR / "w12_h1_ohlc.npz") != manifest["development_track_sha256"]:
        raise ValueError("Frozen development dataset hash changed.")
    return manifest


def verify_inner_selection_artifacts(manifest: dict) -> None:
    classic_path = RUN_DIR / "classic_ml_v1" / "inner_selections.csv"
    with classic_path.open("r", encoding="utf-8-sig", newline="") as stream:
        classic_rows = list(csv.DictReader(stream))
    selected_ridge = [
        row for row in classic_rows
        if row["outer_fold"] == "5" and row["model"] == "ridge"
    ]
    if len(selected_ridge) != 1:
        raise ValueError("Expected exactly one fold-5 Ridge inner selection.")
    ridge_row = selected_ridge[0]
    if int(ridge_row["selected_config_index"]) != 5:
        raise ValueError("Ridge selection index no longer matches the freeze manifest.")
    if json.loads(ridge_row["selected_config"]) != FROZEN_MODELS["ridge"]["config"]:
        raise ValueError("Ridge config no longer matches the fold-5 inner selection.")
    if float(ridge_row["mean_inner_rmse"]) != FROZEN_MODELS["ridge"]["inner_validation_mean_rmse"]:
        raise ValueError("Ridge inner-validation score differs from the freeze manifest.")

    for family in ("ann", "cnn"):
        path = RUN_DIR / "neural_v1" / f"{family}_inner_selections.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        selected = [
            row for row in rows
            if row["outer_fold"] == "5" and row["family"] == family
        ]
        if len(selected) != 1:
            raise ValueError(f"Expected exactly one fold-5 {family.upper()} inner selection.")
        row = selected[0]
        frozen = FROZEN_MODELS[family]
        if int(row["selected_config_index"]) != (5 if family == "ann" else 4):
            raise ValueError(f"{family.upper()} selection index changed.")
        if json.loads(row["selected_config"]) != frozen["config"]:
            raise ValueError(f"{family.upper()} config changed.")
        if float(row["mean_inner_rmse"]) != frozen["inner_validation_mean_rmse"]:
            raise ValueError(f"{family.upper()} inner-validation score changed.")
        if int(row["outer_refit_epochs_median_inner"]) != frozen["epochs"]:
            raise ValueError(f"{family.upper()} epoch selection changed.")
    if manifest["selection_source"]["outer_fold"] != 5:
        raise ValueError("Manifest no longer identifies the final completed inner-validation fold.")


def read_test_bars() -> tuple[list[Bar], dict[str, int], int]:
    from build_dataset import Bar

    bars = []
    date_row_counts: dict[str, int] = defaultdict(int)
    seen_timestamps = set()
    total_rows = 0
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = ["datetime", "open", "high", "low", "close", "volume"]
        if reader.fieldnames != expected:
            raise ValueError(f"Unexpected source columns: {reader.fieldnames!r}")
        for line_number, row in enumerate(reader, start=2):
            timestamp_text = row["datetime"]
            if timestamp_text[:10] < CUTOFF:
                continue
            total_rows += 1
            timestamp = datetime.fromisoformat(timestamp_text)
            if timestamp.tzinfo is None or timestamp.utcoffset().total_seconds() != 7 * 3600:
                raise ValueError(f"Invalid test timezone at source line {line_number}.")
            if timestamp in seen_timestamps:
                raise ValueError(f"Duplicate sealed-test timestamp at source line {line_number}.")
            seen_timestamps.add(timestamp)
            date_text = timestamp.date().isoformat()
            date_row_counts[date_text] += 1
            values = tuple(float(row[key]) for key in ("open", "high", "low", "close", "volume"))
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite sealed-test OHLCV at source line {line_number}.")
            open_, high, low, close, volume = values
            if min(open_, high, low, close) <= 0 or volume < 0:
                raise ValueError(f"Invalid sealed-test OHLCV sign at source line {line_number}.")
            if high < max(open_, close, low) or low > min(open_, close, high):
                raise ValueError(f"Inconsistent sealed-test OHLC bounds at source line {line_number}.")
            bars.append(Bar(timestamp, values, line_number))

    if date_row_counts != EXPECTED_DATE_ROWS or total_rows != sum(EXPECTED_DATE_ROWS.values()):
        raise ValueError("Sealed-test date/row inventory differs from the frozen timestamp-only count.")
    return bars, dict(date_row_counts), total_rows


def close_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    import numpy as np

    if actual.shape != predicted.shape or actual.ndim != 1 or len(actual) == 0:
        raise ValueError("Metric vectors must be non-empty, one-dimensional, and aligned.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metric vectors contain non-finite prices.")
    errors = predicted - actual
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
    }


def bootstrap_date_indices(date_count: int) -> np.ndarray:
    import numpy as np

    if date_count != 5 or BLOCK_DAYS != 2:
        raise ValueError("The approved sealed-test bootstrap requires five dates and 2-day blocks.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    blocks_per_replicate = int(np.ceil(date_count / BLOCK_DAYS))
    starts = rng.integers(
        0, date_count - BLOCK_DAYS + 1,
        size=(BOOTSTRAP_REPLICATES, blocks_per_replicate),
    )
    samples = np.empty((BOOTSTRAP_REPLICATES, date_count), dtype=np.int32)
    for index, block_starts in enumerate(starts):
        dates = np.concatenate([
            np.arange(start, start + BLOCK_DAYS, dtype=np.int32)
            for start in block_starts
        ])
        samples[index] = dates[:date_count]
    return samples


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    import numpy as np

    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def score_and_bootstrap(
    predictions: dict[str, np.ndarray],
    actual: np.ndarray,
    dates: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    import numpy as np

    date_order = sorted(set(dates.tolist()))
    if len(date_order) != 5:
        raise ValueError(f"Expected five sealed-test target dates, got {len(date_order)}.")
    per_date_indices = [np.flatnonzero(dates == date) for date in date_order]
    if [len(indices) for indices in per_date_indices] != [38] * 5:
        raise ValueError("Expected 38 valid W12/h1 test samples on each target date.")
    samples = bootstrap_date_indices(len(date_order))
    reference_names = ("naive_close", "moving_average_3")
    metric_rows = []
    bootstrap_rows = []
    observed = {
        name: close_metrics(actual, values)
        for name, values in predictions.items()
    }
    for name, values in predictions.items():
        row = {"model": name, "samples": len(actual), **observed[name]}
        row.update({
            "seed_rmse_mean": "",
            "seed_rmse_std": "",
            "seed_mae_mean": "",
            "seed_mae_std": "",
        })
        for reference in reference_names:
            row[f"rmse_ratio_to_{reference}"] = observed[name]["rmse"] / observed[reference]["rmse"]
            row[f"mae_ratio_to_{reference}"] = observed[name]["mae"] / observed[reference]["mae"]
        metric_rows.append(row)

        model_rmse = np.empty(BOOTSTRAP_REPLICATES)
        model_mae = np.empty(BOOTSTRAP_REPLICATES)
        for replicate, sampled_dates in enumerate(samples):
            indices = np.concatenate([per_date_indices[day] for day in sampled_dates])
            metrics = close_metrics(actual[indices], values[indices])
            model_rmse[replicate] = metrics["rmse"]
            model_mae[replicate] = metrics["mae"]
        for metric, distribution in (("rmse", model_rmse), ("mae", model_mae)):
            low, high = percentile_interval(distribution)
            bootstrap_rows.append({
                "comparison": "metric_interval",
                "model": name,
                "reference": "",
                "metric": metric,
                "estimate": observed[name][metric],
                "ci95_low": low,
                "ci95_high": high,
                "ratio_estimate": "",
                "ratio_ci95_low": "",
                "ratio_ci95_high": "",
            })

    for name, values in predictions.items():
        if name in reference_names:
            continue
        for reference in reference_names:
            reference_values = predictions[reference]
            rmse_diff = np.empty(BOOTSTRAP_REPLICATES)
            mae_diff = np.empty(BOOTSTRAP_REPLICATES)
            rmse_ratio = np.empty(BOOTSTRAP_REPLICATES)
            mae_ratio = np.empty(BOOTSTRAP_REPLICATES)
            for replicate, sampled_dates in enumerate(samples):
                indices = np.concatenate([per_date_indices[day] for day in sampled_dates])
                model_metric = close_metrics(actual[indices], values[indices])
                reference_metric = close_metrics(actual[indices], reference_values[indices])
                rmse_diff[replicate] = model_metric["rmse"] - reference_metric["rmse"]
                mae_diff[replicate] = model_metric["mae"] - reference_metric["mae"]
                rmse_ratio[replicate] = model_metric["rmse"] / reference_metric["rmse"]
                mae_ratio[replicate] = model_metric["mae"] / reference_metric["mae"]
            for metric, differences, ratios in (
                ("rmse", rmse_diff, rmse_ratio),
                ("mae", mae_diff, mae_ratio),
            ):
                diff_low, diff_high = percentile_interval(differences)
                ratio_low, ratio_high = percentile_interval(ratios)
                estimate = observed[name][metric] - observed[reference][metric]
                ratio_estimate = observed[name][metric] / observed[reference][metric]
                bootstrap_rows.append({
                    "comparison": "paired_model_minus_reference",
                    "model": name,
                    "reference": reference,
                    "metric": metric,
                    "estimate": estimate,
                    "ci95_low": diff_low,
                    "ci95_high": diff_high,
                    "ratio_estimate": ratio_estimate,
                    "ratio_ci95_low": ratio_low,
                    "ratio_ci95_high": ratio_high,
                })
    return metric_rows, bootstrap_rows


def write_csv_exclusive(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty result: {path}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_provenance(path: Path, provenance: dict) -> None:
    temporary_path = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_path, path)


def prepare_attempt_state(
    output_dir: Path, state: dict | None, freeze_commit: str, timestamp: str
) -> tuple[dict, int]:
    state_path = output_dir / "run_state.json"
    if state is None and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    if state is None:
        state = {
            "status": "not_started",
            "attempts": [],
            "prediction_files_written": [],
            "test_data_accessed": False,
        }

    prediction_files = sorted(output_dir.glob("predictions_*.csv"))
    if (
        state["status"] in {"completed", "partial_results_present"}
        or prediction_files
        or state["prediction_files_written"]
    ):
        raise RuntimeError(
            "A completed or partial sealed-test result exists; refusing to evaluate test again."
        )
    if state["status"] == "running":
        state["attempts"].append({
            "event": "previous_attempt_interrupted_before_first_result",
            "timestamp": timestamp,
            "previous_attempt": max(
                (event.get("attempt", 0) for event in state["attempts"]),
                default=0,
            ),
        })
        state["status"] = "failed_before_results"

    attempt_number = 1 + max(
        (event.get("attempt", 0) for event in state["attempts"]),
        default=0,
    )
    state["attempts"].append({
        "event": "attempt_started",
        "attempt": attempt_number,
        "timestamp": timestamp,
        "freeze_commit": freeze_commit,
    })
    state["status"] = "running"
    state["prediction_files_written"] = []
    return state, attempt_number


def write_model_prediction_file(
    output_dir: Path,
    model_name: str,
    target_dates: np.ndarray,
    target_timestamps: np.ndarray,
    base_close: np.ndarray,
    actual_close: np.ndarray,
    predicted_close: np.ndarray,
) -> Path:
    import numpy as np

    if not (
        len(target_dates)
        == len(target_timestamps)
        == len(base_close)
        == len(actual_close)
        == len(predicted_close)
    ):
        raise ValueError(f"{model_name} prediction checkpoint inputs are misaligned.")
    if not np.isfinite(predicted_close).all() or np.any(predicted_close <= 0):
        raise ValueError(f"{model_name} produced invalid close-price predictions.")
    rows = [
        {
            "target_date": str(target_dates[index]),
            "target_timestamp": str(target_timestamps[index]),
            "base_close": float(base_close[index]),
            "actual_close": float(actual_close[index]),
            "predicted_close": float(predicted_close[index]),
        }
        for index in range(len(actual_close))
    ]
    path = output_dir / f"predictions_{model_name}.csv"
    write_csv_exclusive(path, rows)
    return path


def make_markdown_report(
    metric_rows: list[dict], bootstrap_rows: list[dict], manifest: dict
) -> str:
    lines = [
        "# Sealed test: primary W12/h1 OHLC",
        "",
        "Single authorized evaluation of frozen models. Metrics are computed on "
        "predicted close prices after inverse-transforming log-return predictions.",
        "",
        f"- Target cutoff: `{CUTOFF}` (exclusive)",
        f"- Test dates: {manifest['test_timestamp_only_inventory']['date_count']}",
        f"- Raw test rows: {manifest['test_timestamp_only_inventory']['raw_rows']}",
        f"- Eligible test samples: {EXPECTED_TEST_SAMPLES}",
        "- Uncertainty: paired non-circular two-date block bootstrap, "
        f"{BOOTSTRAP_REPLICATES:,} resamples, seed {BOOTSTRAP_SEED}",
        "- Limitation: only five test dates are available; confidence intervals "
        "are unstable and must be interpreted cautiously.",
        "",
        "## Metrics",
        "",
        "| Model | RMSE | MAE | Seed RMSE mean +/- std | Seed MAE mean +/- std "
        "| RMSE / naive | MAE / naive | RMSE / MA3 | MAE / MA3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            f"| {row['model']} | {row['rmse']:.6f} | {row['mae']:.6f} "
            f"| {row['seed_rmse_mean']} +/- {row['seed_rmse_std']} "
            f"| {row['seed_mae_mean']} +/- {row['seed_mae_std']} "
            f"| {row['rmse_ratio_to_naive_close']:.4f} "
            f"| {row['mae_ratio_to_naive_close']:.4f} "
            f"| {row['rmse_ratio_to_moving_average_3']:.4f} "
            f"| {row['mae_ratio_to_moving_average_3']:.4f} |"
        )
    lines.extend([
        "",
        "## Day-block bootstrap intervals",
        "",
        "Paired contrast estimates are model minus reference. Ratios are shown "
        "alongside differences; intervals use the same paired sampled dates.",
        "",
        "| Type | Model | Reference | Metric | Estimate | 95% CI | Ratio estimate | Ratio 95% CI |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ])
    for row in bootstrap_rows:
        reference = row["reference"] or "--"
        ratio = "--" if row["ratio_estimate"] == "" else f"{row['ratio_estimate']:.4f}"
        ratio_ci = (
            "--" if row["ratio_ci95_low"] == ""
            else f"[{row['ratio_ci95_low']:.4f}, {row['ratio_ci95_high']:.4f}]"
        )
        lines.append(
            f"| {row['comparison']} | {row['model']} | {reference} | {row['metric']} "
            f"| {row['estimate']:.6f} "
            f"| [{row['ci95_low']:.6f}, {row['ci95_high']:.6f}] "
            f"| {ratio} | {ratio_ci} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute-test",
        action="store_true",
        help="Explicitly open sealed-test values and perform the one-time evaluation.",
    )
    parser.add_argument(
        "--freeze-commit",
        help="Full commit hash containing the final protocol, manifest, and runner.",
    )
    args = parser.parse_args()
    if not args.execute_test:
        parser.error("No test access performed. Obtain explicit user approval before --execute-test.")
    if not args.freeze_commit:
        parser.error("--freeze-commit is required for the frozen, committed test run.")
    manifest = verify_freeze_gate(args.freeze_commit)
    verify_inner_selection_artifacts(manifest)
    if sha256_file(SOURCE) != EXPECTED_SOURCE_HASH:
        raise ValueError("Source file changed after the freeze-gate check.")

    import msvcrt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_lock_path = OUTPUT_DIR / "run.lock"
    lock_stream = run_lock_path.open("a+b")
    try:
        lock_stream.seek(0)
        if not lock_stream.read(1):
            lock_stream.seek(0)
            lock_stream.write(b"\0")
            lock_stream.flush()
        lock_stream.seek(0)
        msvcrt.locking(lock_stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        lock_stream.close()
        raise RuntimeError("Another sealed-test attempt currently holds the run lock.") from exc

    state_path = OUTPUT_DIR / "run_state.json"
    provenance_path = OUTPUT_DIR / "provenance.json"
    state, attempt_number = prepare_attempt_state(
        OUTPUT_DIR,
        None,
        args.freeze_commit,
        datetime.now().astimezone().isoformat(),
    )

    provenance = {
        "status": "started",
        "attempt": attempt_number,
        "events": state["attempts"],
        "freeze_commit": args.freeze_commit,
        "runner_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(PROTOCOL),
        "freeze_manifest_sha256": sha256_file(FREEZE_MANIFEST),
        "source_sha256": EXPECTED_SOURCE_HASH,
        "development_source_rows_before_cutoff": 19944,
        "development_snapshot_sha256": manifest["development_snapshot_sha256"],
        "development_track_sha256": manifest["development_track_sha256"],
        "track": "w12_h1_ohlc",
        "cutoff_exclusive": CUTOFF,
        "test_labels_or_metrics_read": state["test_data_accessed"],
        "test_evaluation_count": 0,
        "models": manifest["models"],
        "bootstrap": manifest["evaluation"]["bootstrap"],
        "versions": {"python": sys.version, "platform": platform.platform()},
    }
    write_provenance(provenance_path, provenance)
    write_provenance(state_path, state)
    try:
        import numpy as np
        import torch

        from build_dataset import build_track
        from run_baselines import moving_average_3_price
        from run_classic_ml import new_model
        from run_neural import fit_fixed_epochs

        with np.load(RUN_DIR / "w12_h1_ohlc.npz", allow_pickle=False) as data:
            train_x = data["X"].astype(np.float32)
            train_y = data["y_log_return"].astype(np.float64)
            train_dates = data["target_date"]
        if len(train_x) != 11821 or np.any(train_dates >= CUTOFF):
            raise ValueError("Development dataset count/cutoff differs from the frozen protocol.")

        state["test_data_accessed"] = True
        state["attempts"].append({
            "event": "sealed_test_data_access_started",
            "attempt": attempt_number,
            "timestamp": datetime.now().astimezone().isoformat(),
        })
        provenance["events"] = state["attempts"]
        provenance["test_labels_or_metrics_read"] = True
        write_provenance(provenance_path, provenance)
        write_provenance(state_path, state)
        test_bars, date_row_counts, test_raw_rows = read_test_bars()
        test_dataset = build_track(test_bars, window_size=12, horizon=1, feature_set="ohlc")
        if len(test_dataset["X"]) != EXPECTED_TEST_SAMPLES:
            raise ValueError(
                f"Expected {EXPECTED_TEST_SAMPLES} eligible test samples, got {len(test_dataset['X'])}."
            )
        test_dates = test_dataset["target_date"]
        test_origins = test_dataset["origin_timestamp"]
        test_targets = test_dataset["target_timestamp"]
        if np.any(test_dates < CUTOFF) or np.any(test_origins < f"{CUTOFF}T00:00:00+07:00"):
            raise ValueError("Test dataset includes a development-date origin or target.")
        if np.any(test_targets < f"{CUTOFF}T00:00:00+07:00"):
            raise ValueError("Test dataset includes a pre-cutoff target.")
        actual = test_dataset["target_close"]
        base_close = test_dataset["base_close"]
        x_test = test_dataset["X"]
        if len(set(test_dates.tolist())) != len(date_row_counts):
            raise ValueError("Test samples do not cover the expected test dates.")

        predictions = {}

        def persist_model_predictions(model_name: str, values: np.ndarray) -> None:
            path = write_model_prediction_file(
                OUTPUT_DIR,
                model_name,
                test_dates,
                test_targets,
                base_close,
                actual,
                values,
            )
            predictions[model_name] = values
            state["prediction_files_written"].append(path.name)
            state["status"] = "partial_results_present"
            state["attempts"].append({
                "event": "model_prediction_written",
                "attempt": attempt_number,
                "model": model_name,
                "file": path.name,
                "timestamp": datetime.now().astimezone().isoformat(),
            })
            provenance["events"] = state["attempts"]
            provenance["status"] = "partial_results_present"
            provenance["model_prediction_files_written"] = state["prediction_files_written"]
            write_provenance(provenance_path, provenance)
            write_provenance(state_path, state)

        persist_model_predictions("naive_close", base_close.copy())
        persist_model_predictions(
            "moving_average_3",
            moving_average_3_price(x_test, base_close, close_channel=3),
        )

        ridge = new_model("ridge", FROZEN_MODELS["ridge"]["config"], seed=0)
        ridge.fit(train_x.reshape(len(train_x), -1), train_y)
        ridge_return = np.asarray(
            ridge.predict(x_test.reshape(len(x_test), -1)), dtype=np.float64
        )
        persist_model_predictions("ridge", base_close * np.exp(ridge_return))

        neural_seed_predictions = {}
        for family in ("ann", "cnn"):
            model = FROZEN_MODELS[family]
            seed_predictions = [
                fit_fixed_epochs(
                    family,
                    model["config"],
                    seed,
                    model["epochs"],
                    train_x,
                    train_y,
                    x_test,
                    base_close,
                )
                for seed in model["seeds"]
            ]
            neural_seed_predictions[family] = seed_predictions
            persist_model_predictions(family, np.mean(np.stack(seed_predictions), axis=0))

        metric_rows, bootstrap_rows = score_and_bootstrap(predictions, actual, test_dates)
        for row in metric_rows:
            family = row["model"]
            if family in neural_seed_predictions:
                seed_metrics = [
                    close_metrics(actual, seed_prediction)
                    for seed_prediction in neural_seed_predictions[family]
                ]
                for metric in ("rmse", "mae"):
                    values = [item[metric] for item in seed_metrics]
                    row[f"seed_{metric}_mean"] = float(np.mean(values))
                    row[f"seed_{metric}_std"] = float(np.std(values, ddof=1))
        write_csv_exclusive(OUTPUT_DIR / "metrics.csv", metric_rows)
        write_csv_exclusive(OUTPUT_DIR / "day_block_bootstrap.csv", bootstrap_rows)
        report_path = OUTPUT_DIR / "SEALED_TEST_REPORT.md"
        with report_path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(make_markdown_report(metric_rows, bootstrap_rows, manifest))

        if sha256_file(SOURCE) != EXPECTED_SOURCE_HASH:
            raise RuntimeError("Source data changed during the sealed-test evaluation.")
        state["status"] = "completed"
        state["completed_at"] = datetime.now().astimezone().isoformat()
        state["test_evaluation_count"] = 1
        state["test_labels_or_metrics_read"] = True
        provenance.update({
            "status": "completed",
            "events": state["attempts"],
            "test_labels_or_metrics_read": True,
            "test_evaluation_count": 1,
            "test_raw_rows": test_raw_rows,
            "test_rows_by_date": date_row_counts,
            "test_valid_samples": len(actual),
            "test_target_dates": sorted(set(test_dates.tolist())),
            "source_sha256_after_run": sha256_file(SOURCE),
            "source_unchanged_during_run": True,
            "model_prediction_files_written": state["prediction_files_written"],
            "versions": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "scikit-learn": importlib.metadata.version("scikit-learn"),
                "xgboost": importlib.metadata.version("xgboost"),
                "scipy": importlib.metadata.version("scipy"),
            },
        })
        write_provenance(provenance_path, provenance)
        write_provenance(state_path, state)
        print(json.dumps({
            "status": "completed",
            "test_dates": len(set(test_dates.tolist())),
            "test_samples": len(actual),
            "output_directory": str(OUTPUT_DIR),
            "test_evaluations": 1,
        }, indent=2))
        return 0
    except BaseException as exc:
        state["status"] = (
            "failed_before_results"
            if not state["prediction_files_written"]
            else "partial_results_present"
        )
        state["attempts"].append({
            "event": state["status"],
            "attempt": attempt_number,
            "timestamp": datetime.now().astimezone().isoformat(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
        provenance.update({
            "status": state["status"],
            "events": state["attempts"],
            "test_labels_or_metrics_read": state["test_data_accessed"],
            "model_prediction_files_written": state["prediction_files_written"],
        })
        write_provenance(provenance_path, provenance)
        write_provenance(state_path, state)
        raise
    finally:
        lock_stream.seek(0)
        msvcrt.locking(lock_stream.fileno(), msvcrt.LK_UNLCK, 1)
        lock_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
