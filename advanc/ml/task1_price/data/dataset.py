"""Grid + targets + features in one table (one row per prediction time)."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from advanc.ml.task1_price.data.loader import load_bars, to_session_grid
from advanc.ml.task1_price.data.targets import make_targets
from advanc.ml.task1_price.features.build import FEATURE_NAMES, build_features
from advanc.ml.task1_price.features.cross import CROSS_FROM_1M, CROSS_FROM_5M, cross_features

META = ["date", "session", "t_end", "t_target", "close", "y_price", "y_ret_bps"]


@dataclass
class Dataset:
    interval: str
    frame: pd.DataFrame
    features: list = field(default_factory=list)
    cross: list = field(default_factory=list)


def build_dataset(interval: str, with_cross: bool = False) -> Dataset:
    grid = to_session_grid(load_bars(interval), interval)
    lab = make_targets(grid, interval)
    feats = build_features(grid, interval)
    frame = lab[META].join(feats)
    cross_cols = []
    if with_cross:
        cross_cols = CROSS_FROM_5M if interval == "1m" else CROSS_FROM_1M
        frame = frame.join(cross_features(lab, interval))
    frame = frame.dropna(subset=["y_price"] + FEATURE_NAMES + cross_cols)
    return Dataset(interval=interval, frame=frame, features=list(FEATURE_NAMES), cross=list(cross_cols))
