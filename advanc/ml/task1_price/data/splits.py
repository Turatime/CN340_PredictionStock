"""Chronological, day-based splits.

Whole days go to train, val or test, and a label never crosses a day, so no
label overlaps two splits (no purge/embargo needed).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from advanc.ml.task1_price.config import CV_FOLDS, N_TEST_DAYS, N_VAL_DAYS


@dataclass
class DaySplit:
    train_days: list
    val_days: list
    test_days: list

    def describe(self) -> str:
        def rng(d):
            return f"{d[0]} to {d[-1]} ({len(d)} days)"
        return (f"train {rng(self.train_days)} | val {rng(self.val_days)} | "
                f"test {rng(self.test_days)}")


def make_split(days, n_val: int = N_VAL_DAYS, n_test: int = N_TEST_DAYS) -> DaySplit:
    days = sorted(days)
    if len(days) < n_val + n_test + CV_FOLDS + 1:
        raise ValueError(f"not enough days ({len(days)}) for the split")
    return DaySplit(days[: -(n_val + n_test)], days[-(n_val + n_test): -n_test], days[-n_test:])


def day_folds(dates: pd.Series, train_days, n_folds: int = CV_FOLDS):
    """Expanding day-blocked folds inside the train days.

    Train days are cut into n_folds + 1 contiguous blocks. Fold i fits on blocks
    0..i-1 and validates on block i, so validation days are always later than
    the days used for fitting. Returns positional (fit_idx, val_idx) pairs into `dates`.
    """
    blocks = np.array_split(np.array(sorted(train_days), dtype=object), n_folds + 1)
    dates = np.asarray(dates)
    folds = []
    for i in range(1, n_folds + 1):
        fit_days = set(np.concatenate(blocks[:i]))
        val_days = set(blocks[i])
        fit_idx = np.where(np.isin(dates, list(fit_days)))[0]
        val_idx = np.where(np.isin(dates, list(val_days)))[0]
        folds.append((fit_idx, val_idx))
    return folds
