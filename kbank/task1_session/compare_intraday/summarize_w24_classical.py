"""Rebuild the W=24 classical-only report from stored predictions."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
OUTPUT_DIR = RUN_DIR / "ablations" / "w24_h1_ohlc"
PROVENANCE_PATH = OUTPUT_DIR / "provenance.json"
EXPECTED_MODELS = {
    "naive_close", "drift", "moving_average_3",
    "ridge", "lasso", "random_forest", "xgboost", "rbf_svr",
}
CUTOFF = "2026-10-21"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def pooled_metrics(rows: list[dict]) -> dict[str, float | int]:
    if not rows:
        raise ValueError("Cannot aggregate an empty prediction group.")
    actual = [row["actual"] for row in rows]
    predicted = [row["predicted"] for row in rows]
    return {
        "samples": len(rows),
        "mae": sum(abs(pred - true) for true, pred in zip(actual, predicted)) / len(rows),
        "rmse": math.sqrt(
            sum((pred - true) ** 2 for true, pred in zip(actual, predicted)) / len(rows)
        ),
    }


def write_metrics(rows: list[dict]) -> None:
    path = OUTPUT_DIR / "metrics_by_fold_and_pooled.csv"
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    if provenance.get("track") != "w24_h1_ohlc":
        raise ValueError("Provenance is not for the W=24, h=1, OHLC track.")
    if provenance.get("status") != "completed_classical_only":
        raise ValueError("W=24 run is not recorded as classical-only complete.")

    metrics_by_fold = read_csv(OUTPUT_DIR / "baseline" / "fold_metrics.csv")
    metrics_by_fold += read_csv(OUTPUT_DIR / "classic_ml" / "fold_metrics.csv")
    predictions_raw = read_csv(OUTPUT_DIR / "baseline" / "outer_predictions.csv")
    predictions_raw += read_csv(OUTPUT_DIR / "classic_ml" / "outer_predictions.csv")

    predictions: dict[tuple[int, str, str, str], dict] = {}
    for row in predictions_raw:
        if row.get("seed", "mean") not in ("", "mean", None):
            continue
        if row["target_date"] >= CUTOFF:
            raise ValueError(f"Sealed-test target encountered: {row['target_date']}")
        key = (
            int(row["fold"]),
            row["target_date"],
            row["target_timestamp"],
            row["model"],
        )
        if key in predictions:
            raise ValueError(f"Duplicate prediction row: {key}")
        predictions[key] = {
            "actual": float(row["actual_close"]),
            "predicted": float(row["predicted_close"]),
        }

    models = {key[3] for key in predictions}
    if models != EXPECTED_MODELS:
        raise ValueError(f"Unexpected completed model set: {sorted(models)}")
    naive_keys = {key[:3] for key in predictions if key[3] == "naive_close"}
    for model in EXPECTED_MODELS:
        model_keys = {key[:3] for key in predictions if key[3] == model}
        if model_keys != naive_keys:
            raise ValueError(f"Validation prediction keys do not align for {model}.")

    result_rows = []
    for model in sorted(EXPECTED_MODELS):
        model_metrics = [
            row for row in metrics_by_fold
            if row["model"] == model
        ]
        if len(model_metrics) != 5:
            raise ValueError(f"Expected five fold metric rows for {model}.")
        for row in model_metrics:
            fold = int(row["fold"])
            result_rows.append({
                "scope": "fold",
                "fold": fold,
                "model": model,
                "samples": int(row["validation_samples"]),
                "mae": float(row["mae"]),
                "rmse": float(row["rmse"]),
            })
        pooled = pooled_metrics([
            value for key, value in predictions.items() if key[3] == model
        ])
        result_rows.append({
            "scope": "pooled",
            "fold": "",
            "model": model,
            **pooled,
        })

    for row in result_rows:
        fold = row["fold"]
        scope = row["scope"]
        for baseline in ("naive_close", "moving_average_3"):
            reference = next(
                item for item in result_rows
                if item["scope"] == scope
                and item["fold"] == fold
                and item["model"] == baseline
            )
            suffix = "naive" if baseline == "naive_close" else "ma3"
            row[f"mae_ratio_to_{suffix}"] = row["mae"] / reference["mae"]
            row[f"rmse_ratio_to_{suffix}"] = row["rmse"] / reference["rmse"]

    result_rows.sort(
        key=lambda row: (
            row["model"],
            6 if row["scope"] == "pooled" else int(row["fold"]),
        )
    )
    write_metrics(result_rows)
    best = min(
        (
            row for row in result_rows
            if row["scope"] == "pooled"
            and row["model"] not in {"naive_close", "drift", "moving_average_3"}
        ),
        key=lambda row: row["rmse"],
    )
    report_lines = [
        "# Ablation results: W=24, h=1, OHLC (classical-only)",
        "",
        f"- Development-only data; target cutoff exclusive `{CUTOFF}`.",
        "- Five outer folds, one-date embargo, three inner folds, and six fixed "
        "configurations per classical estimator. Configuration selection used "
        "inner validation only.",
        "- Baselines and all five classical ML estimators completed. ANN/CNN were "
        "skipped by user decision after ANN exceeded the frozen parameter cap.",
        "- No test labels or metrics were used. This descriptive ablation does "
        "not change the primary-track decision criteria.",
        "",
        "| Fold | Model | N | MAE | RMSE | MAE/naive | RMSE/naive | MAE/MA3 | RMSE/MA3 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result_rows:
        fold_label = row["fold"] if row["scope"] == "fold" else "pooled"
        report_lines.append(
            f"| {fold_label} | {row['model']} | {row['samples']} | "
            f"{row['mae']:.6f} | {row['rmse']:.6f} | "
            f"{row['mae_ratio_to_naive']:.4f} | {row['rmse_ratio_to_naive']:.4f} | "
            f"{row['mae_ratio_to_ma3']:.4f} | {row['rmse_ratio_to_ma3']:.4f} |"
        )
    report_lines.extend([
        "",
        f"Among the completed classical models, pooled RMSE is lowest for "
        f"**{best['model']}** ({best['rmse']:.6f}); its pooled MAE is "
        f"{best['mae']:.6f}. This does not select a final model.",
        "",
        "## ANN/CNN constraint",
        "",
        "W=24 with OHLC has 96 input values. The frozen ANN width-64 architecture "
        "requires 6,273 parameters, exceeding the protocol cap of 5,000. The ANN "
        "run stopped during inner validation; after user direction, this track "
        "is finalized as classical-only. No model grid or parameter cap was changed.",
        "",
    ])
    report_path = OUTPUT_DIR / "ABLATION_RESULTS.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    current_source_hash = sha256_file(TASK_DIR.parents[1] / "data" / "KBANK_5m.csv")
    if current_source_hash != provenance["source_sha256"]:
        raise ValueError("Source data hash differs from the frozen run provenance.")
    provenance["w24_summary_script_sha256"] = sha256_file(Path(__file__))
    provenance["w24_summary_script_commit"] = provenance.get(
        "w24_summary_script_commit", "pending"
    )
    provenance["source_sha256_after_summary"] = current_source_hash
    provenance["summary_outputs_sha256"] = {
        "ABLATION_RESULTS.md": sha256_file(report_path),
        "metrics_by_fold_and_pooled.csv": sha256_file(
            OUTPUT_DIR / "metrics_by_fold_and_pooled.csv"
        ),
    }
    PROVENANCE_PATH.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Updated W24 classical-only summary in {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
