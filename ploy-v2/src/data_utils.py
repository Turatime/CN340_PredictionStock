"""
Shared helpers for loading the model-ready CSVs (from prepare_dataset.py)
and turning them into (X, y) arrays for any of the 3 tasks.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def load_split(ticker: str, split: str) -> pd.DataFrame:
    """split is one of 'train', 'val', 'test'."""
    path = config.PROCESSED_DATA_DIR / f"{ticker}_{split}_model.csv"
    return pd.read_csv(path, parse_dates=["Date"])


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in config.NON_FEATURE_COLS]


def prepare_xy(df: pd.DataFrame, target_col: str, feature_cols: list[str]):
    """Drops any row with a NaN in the chosen features or target (this only
    ever affects the first ~20 rows of train, from rolling-window warm-up)
    and returns (X, y, dates) as plain numpy/pandas objects."""
    clean = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    X = clean[feature_cols].values
    y = clean[target_col].values
    dates = clean["Date"].values
    return X, y, dates
