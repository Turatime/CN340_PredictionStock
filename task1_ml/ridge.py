"""Ridge regression written with numpy only (no scikit-learn), used as the "Ridge" model.

    min_w  ||y - b - Xs w||^2 + alpha ||w||^2        Xs = standardized X

Standardize X with the training mean and standard deviation, centre y, then
    w = (Xs'Xs + alpha I)^-1 Xs'(y - mean(y)),   b = mean(y)
The intercept is not penalized. tests/task1_ml/test_ridge.py checks that the result
matches sklearn's StandardScaler + Ridge to 1e-8.
"""
from __future__ import annotations

import numpy as np


class OwnRidge:
    def __init__(self, alpha: float = 100.0):
        self.alpha = float(alpha)

    def fit(self, X, y) -> "OwnRidge":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)  # a constant column gets weight 0 anyway
        Xs = (X - self.mean_) / self.scale_
        self.y_mean_ = y.mean()
        A = Xs.T @ Xs + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(A, Xs.T @ (y - self.y_mean_))
        return self

    def predict(self, X) -> np.ndarray:
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        return self.y_mean_ + Xs @ self.coef_
