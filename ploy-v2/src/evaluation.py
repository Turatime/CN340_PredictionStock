"""
Shared metric helpers so every task prints results in the same format.
"""

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)


def evaluate_classification(y_true, y_pred) -> dict:
    """Binary classification metrics, as percentages."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred) * 100,
        "Precision": precision_score(y_true, y_pred, zero_division=0) * 100,
        "Recall": recall_score(y_true, y_pred, zero_division=0) * 100,
        "F1": f1_score(y_true, y_pred, zero_division=0) * 100,
    }


def evaluate_regression(y_true, y_pred) -> dict:
    """Regression metrics, in the target's native units (THB)."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def format_metrics(metrics: dict) -> str:
    parts = []
    for name, value in metrics.items():
        if name in ("Accuracy", "Precision", "Recall", "F1"):
            parts.append(f"{name}={value:.2f}%")
        else:
            parts.append(f"{name}={value:.4f}")
    return ", ".join(parts)
