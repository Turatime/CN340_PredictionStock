"""The one train / val / test split of Task 1 (session close), by target day.

train  every choice is made here, with walk-forward CV inside train only
val    walk-forward; picks one finalist per round, nothing else
test   frozen config, run live; nothing is chosen on it
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_session.config import TRAIN_END, VAL_END


def part(dates) -> np.ndarray:
    d = pd.DatetimeIndex(pd.to_datetime(dates)).tz_localize(None).normalize()
    return np.where(d <= pd.Timestamp(TRAIN_END), "train", np.where(d <= pd.Timestamp(VAL_END), "val", "test"))


def train_mask(frame: pd.DataFrame) -> np.ndarray:
    return part(frame["date"]) == "train"


def val_days(round_name: str) -> list:
    """Val target days present in the 1h base dataset (every interval is scored on these)."""
    from advanc.ml.task1_session.data.dataset import build_dataset, load_sources
    from advanc.ml.task1_session.features.build import feature_list
    days = build_dataset(load_sources("1h"), round_name, feature_list(round_name, ("base",)))["date"]
    return sorted(d for d in pd.to_datetime(days) if part([d])[0] == "val")
