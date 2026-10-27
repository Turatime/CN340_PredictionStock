"""Task 1 target: the close 15 minutes after the prediction time."""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_price.config import HORIZON_MIN, TARGET_SCALE, bars


def make_targets(grid: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Adds y_price (baht), y_ret_bps (15-minute return in basis points) and t_target.

    The shift is done inside each (date, session) group, so a label never crosses
    the lunch break or the night. Rows without a target in the same session get NaN.
    """
    h = bars(HORIZON_MIN, interval)
    groups = grid.groupby(["date", "session"], sort=False)
    out = grid.copy()
    out["y_price"] = groups["close"].shift(-h)
    out["t_target"] = groups["t_end"].shift(-h)
    out["y_ret_bps"] = (out["y_price"] / out["close"] - 1.0) * TARGET_SCALE
    return out


def label_is_exact(df: pd.DataFrame) -> bool:
    """True when every labelled row targets exactly HORIZON_MIN minutes ahead."""
    lab = df.dropna(subset=["y_price"])
    gap = (lab["t_target"] - lab["t_end"]).dt.total_seconds() / 60.0
    return bool(np.allclose(gap.values, HORIZON_MIN))
