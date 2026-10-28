"""Rows for the two rounds.

Every row has `date` (the day whose price is forecast), `feature_date` (last day
whose data the row may use), `close` (base price = the naive forecast), `y_price`
(the real target price), `y_ret_bps` (target as a return from the base) and the features.

morning   : base = close of day d, target = morning close of day d+1
afternoon : base = morning close of day d, target = close of day d
"""
from __future__ import annotations

import pandas as pd

from advanc.ml.task1_session.config import TARGET_SCALE
from advanc.ml.task1_session.features.build import (AFTERNOON_ROUND_FEATURES, MORNING_ROUND_FEATURES,
                                                    history_features, morning_features)

FEATURES = {"morning": MORNING_ROUND_FEATURES, "afternoon": AFTERNOON_ROUND_FEATURES}


def morning_rows(day: pd.DataFrame, next_date=None) -> pd.DataFrame:
    """Target day = next row of the daily table. `next_date` adds one live row for the
    day after the last one in the table (its target is unknown)."""
    hist = history_features(day)
    rows = hist.copy()
    rows["feature_date"] = day.index
    rows["close"] = day["close"]
    target_dates = list(day.index[1:]) + [pd.Timestamp(next_date) if next_date is not None else pd.NaT]
    rows["date"] = target_dates
    rows["y_price"] = day["m_close"].shift(-1)
    rows["dow"] = pd.DatetimeIndex(rows["date"]).dayofweek
    if next_date is None:
        rows = rows.iloc[:-1]
    return _finish(rows, "morning")


def afternoon_rows(day: pd.DataFrame) -> pd.DataFrame:
    hist = history_features(day).shift(1).add_prefix("h_")  # yesterday's close
    rows = pd.concat([hist, morning_features(day)], axis=1)
    rows["feature_date"] = day.index
    rows["date"] = day.index
    rows["close"] = day["m_close"]
    rows["y_price"] = day["close"]
    rows["dow"] = day.index.dayofweek
    return _finish(rows, "afternoon")


def _finish(rows: pd.DataFrame, round_name: str) -> pd.DataFrame:
    rows = rows.reset_index(drop=True)
    rows["y_ret_bps"] = (rows["y_price"] / rows["close"] - 1.0) * TARGET_SCALE
    rows["round"] = round_name
    return rows[["date", "feature_date", "round", "close", "y_price", "y_ret_bps"] + FEATURES[round_name]]


def build_dataset(day: pd.DataFrame, round_name: str) -> pd.DataFrame:
    """Training rows: target known and every feature defined (drops the 20-day warm-up)."""
    rows = morning_rows(day) if round_name == "morning" else afternoon_rows(day)
    return rows.dropna(subset=["y_price"] + FEATURES[round_name]).reset_index(drop=True)
