"""Reproduce the Track A inner-validation selections and fold report."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "compare_20261101_v1"
TRACK_DIR = RUN_DIR / "track_a_v2"
OUTPUT = TRACK_DIR / "track_a_report.md"
METHODS = {
    "huber_regressor": "HuberRegressor",
    "ann_huber": "ANN (Huber loss)",
    "cnn_huber": "CNN (Huber loss)",
}


def main() -> None:
    summary = json.loads((TRACK_DIR / "track_a_summary.json").read_text(encoding="utf-8"))
    lines = [
        "# Track A development results",
        "",
        "Selected configuration per method by lowest mean inner-validation RMSE "
        "across outer folds 1–4. Fold 5 was excluded from the tuning artifact.",
        "",
        "| Method | Trial | Config | Fold | RMSE | MAE | RMSE/naive | MAE/naive | RMSE/v1 | MAE/v1 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, display_name in METHODS.items():
        candidates = [
            (trial_id, row)
            for trial_id, row in (
                ("A0101", _read_trial("A0101")),
                ("A0102", _read_trial("A0102")),
                ("A0201", _read_trial("A0201")),
                ("A0202", _read_trial("A0202")),
                ("A0301", _read_trial("A0301")),
                ("A0302", _read_trial("A0302")),
            )
            if row["method"] == method
        ]
        trial_id, result = min(candidates, key=lambda pair: pair[1]["inner_cv_mean_rmse"])
        for fold in result["folds"]:
            lines.append(
                f"| {display_name} | {trial_id} | "
                f"`{json.dumps(result['config'], sort_keys=True)}` | {fold['fold']} | "
                f"{fold['rmse']:.6f} | {fold['mae']:.6f} | "
                f"{fold['rmse_ratio_to_naive']:.4f} | "
                f"{fold['mae_ratio_to_naive']:.4f} | "
                f"{fold['rmse_ratio_to_v1']:.4f} | "
                f"{fold['mae_ratio_to_v1']:.4f} |"
            )
        lines.append("")

    lines.extend([
        f"Experiments counted: {summary['experiments_counted']}/30.",
        "None of the selected methods passed the full or partial v2 acceptance gate; "
        "pooled MAE/naive exceeded 1.06 for all three.",
        "Development-only report; sealed test was not read.",
        "",
    ])
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUTPUT)


def _read_trial(trial_id: str) -> dict:
    return json.loads((TRACK_DIR / f"{trial_id}.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
