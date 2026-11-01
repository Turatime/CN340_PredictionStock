"""Analyze stored classic-ML predictions without fitting any models."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = TASK_DIR / "runs" / "compare_20261101_v1"
CLASSIC_DIR = RUN_DIR / "classic_ml_v1"
CLASSIC_PREDICTIONS = CLASSIC_DIR / "outer_predictions.csv"
BASELINE_PREDICTIONS = RUN_DIR / "baseline_v1" / "outer_predictions.csv"
OUTPUT_CSV = CLASSIC_DIR / "supplementary_diagnostics.csv"
OUTPUT_MD = CLASSIC_DIR / "SUPPLEMENTARY_DIAGNOSTICS.md"


def tick_size(price: float) -> float:
    if price < 2:
        return 0.01
    if price < 5:
        return 0.02
    if price < 10:
        return 0.05
    if price < 25:
        return 0.10
    if price < 100:
        return 0.25
    if price < 200:
        return 0.50
    return 1.00


def read_mean_predictions(path: Path) -> dict[tuple[int, str, str, str], dict]:
    result = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("seed", "mean") != "mean":
                continue
            key = (
                int(row["fold"]),
                row["model"],
                row["target_date"],
                row["target_timestamp"],
            )
            if key in result:
                raise ValueError(f"Duplicate mean prediction key: {key}")
            result[key] = row
    return result


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    if OUTPUT_CSV.exists() or OUTPUT_MD.exists():
        raise FileExistsError("Refusing to overwrite existing supplemental diagnostics.")
    if not CLASSIC_PREDICTIONS.is_file() or not BASELINE_PREDICTIONS.is_file():
        raise FileNotFoundError("Stored classic or baseline prediction files are missing.")

    classic = read_mean_predictions(CLASSIC_PREDICTIONS)
    baselines = read_mean_predictions(BASELINE_PREDICTIONS)
    keys = sorted(classic)
    if not keys:
        raise ValueError("No stored classic mean predictions found.")

    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for key in keys:
        row = classic[key]
        model = row["model"]
        base = float(row["base_close"])
        actual = float(row["actual_close"])
        predicted = float(row["predicted_close"])
        if not (base > 0 and actual > 0 and predicted > 0):
            raise ValueError(f"Non-positive price in stored prediction: {key}")
        grouped[(key[0], model)].append(row)

    rows = []
    for (fold, model), predictions in sorted(grouped.items()):
        baseline_keys = [
            (fold, "moving_average_3", row["target_date"], row["target_timestamp"])
            for row in predictions
        ]
        if any(key not in baselines for key in baseline_keys):
            raise ValueError(f"Baseline predictions do not align for fold {fold}.")
        base_errors = []
        model_errors = []
        changed_actual = []
        changed_correct = []
        under_tick_count = 0
        for row, key in zip(predictions, baseline_keys):
            base = float(row["base_close"])
            actual = float(row["actual_close"])
            predicted = float(row["predicted_close"])
            tick = tick_size(base)
            under_tick_count += abs(predicted - base) < tick
            baseline_prediction = baselines[key]
            if baseline_prediction["model"] != "moving_average_3":
                raise ValueError(f"Missing moving_average_3 baseline for {key}")
            baseline_actual = float(baseline_prediction["actual_close"])
            baseline_base = float(baseline_prediction["base_close"])
            if actual != baseline_actual or base != baseline_base:
                raise ValueError(f"Actual/base close mismatch between runs for {key}")
            baseline_close = float(baseline_prediction["predicted_close"])
            model_errors.append((predicted - actual) ** 2)
            base_errors.append((baseline_close - actual) ** 2)
            if actual != base:
                changed_actual.append(1)
                predicted_up = predicted > base
                actual_up = actual > base
                changed_correct.append(predicted_up == actual_up)

        model_rmse = (sum(model_errors) / len(model_errors)) ** 0.5
        moving_average_rmse = (sum(base_errors) / len(base_errors)) ** 0.5
        rows.append(
            {
                "fold": fold,
                "model": model,
                "validation_samples": len(predictions),
                "less_than_one_tick_count": under_tick_count,
                "less_than_one_tick_fraction": under_tick_count / len(predictions),
                "model_rmse_price": model_rmse,
                "moving_average_3_rmse_price": moving_average_rmse,
                "rmse_ratio_to_moving_average_3": model_rmse / moving_average_rmse,
                "changed_actual_samples": len(changed_actual),
                "directional_accuracy_changed_actual": (
                    sum(changed_correct) / len(changed_correct) if changed_correct else ""
                ),
                "directional_accuracy_changed_actual_percent": (
                    100 * sum(changed_correct) / len(changed_correct) if changed_correct else ""
                ),
                "unchanged_actual_samples_excluded": len(predictions) - len(changed_actual),
            }
        )

    write_csv(
        OUTPUT_CSV,
        [
            "fold",
            "model",
            "validation_samples",
            "less_than_one_tick_count",
            "less_than_one_tick_fraction",
            "model_rmse_price",
            "moving_average_3_rmse_price",
            "rmse_ratio_to_moving_average_3",
            "changed_actual_samples",
            "directional_accuracy_changed_actual",
            "directional_accuracy_changed_actual_percent",
            "unchanged_actual_samples_excluded",
        ],
        rows,
    )
    lines = [
        "# Supplemental diagnostics for completed classical ML run",
        "",
        "Calculated from the saved outer-fold predictions only; no models were "
        "refit. A prediction is under one tick when "
        "`abs(predicted_close - close_t) < tick_size(close_t)`, using SET tiers "
        "0.01 (<2), 0.02 (<5), 0.05 (<10), 0.10 (<25), 0.25 (<100), "
        "0.50 (<200), and 1.00 (>=200).",
        "",
        "Conditional directional accuracy excludes rows where actual close "
        "equals `close_t`; on the remaining rows, exact predicted ties count as "
        "non-up, consistent with the protocol.",
        "",
        "| Fold | Model | <1 tick | RMSE | MA RMSE | RMSE / MA | Changed rows | Direction accuracy on changed rows |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        accuracy = (
            f"{row['directional_accuracy_changed_actual_percent']:.2f}%"
            if row["directional_accuracy_changed_actual_percent"] != ""
            else "n/a"
        )
        lines.append(
            f"| {row['fold']} | {row['model']} | "
            f"{row['less_than_one_tick_fraction']:.2%} "
            f"({row['less_than_one_tick_count']}/{row['validation_samples']}) | "
            f"{row['model_rmse_price']:.6f} | {row['moving_average_3_rmse_price']:.6f} | "
            f"{row['rmse_ratio_to_moving_average_3']:.4f} | "
            f"{row['changed_actual_samples']}/{row['validation_samples']} | {accuracy} |"
        )
    lines.extend(["", "Full precision is in `supplementary_diagnostics.csv`.", ""])
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(rows)} fold/model diagnostic rows without refitting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
