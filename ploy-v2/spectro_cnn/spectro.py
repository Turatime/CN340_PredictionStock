"""
Spectrogram (CWT) image builder for the CNN branch.

Every sample is ONE trading day t:
    input  = 3-channel image built ONLY from the 64 rows ending on day t
             (return, delta log volume, (High-Low)/Close)  -> shape (3, 31, 64)
    labels = the processed CSVs' Target_* columns of row t, which prepare_dataset.py
             already shifted to "tomorrow" (next-day close / up-down / even-odd).

The three processed CSVs (train/val/test) are stitched back into one ordered series so
that the first samples of val/test can look back into the preceding split. That is
allowed: those rows are all known at day t. What is NOT allowed is a label crossing a
split boundary, and prepare_dataset.py already embargoes one row at each boundary.

Two sample-selection modes (see select_samples):
  "team"   : same split rows as the team (1-row label gap). Main result, comparable
             with results/ and task4 summary.
  "strict" : additionally removes the last WIN-1 train rows and the last WIN-1 val rows,
             so no input window of a later split overlaps any input window of an
             earlier split. Robustness check.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pywt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

WIN = 64
SCALES = np.arange(2, 33)          # 31 scales, Morlet scale ~ period in days
WAVELET = "morl"
CHANNELS = ("return_1d", "dlogvol", "range_pct")


def load_series(ticker: str) -> pd.DataFrame:
    """Train+val+test stitched in date order, with a `split` column."""
    parts = []
    for s in ("train", "val", "test"):
        d = pd.read_csv(config.PROCESSED_DATA_DIR / f"{ticker}_{s}_model.csv", parse_dates=["Date"])
        d["split"] = s
        parts.append(d)
    df = pd.concat(parts).sort_values("Date").reset_index(drop=True)
    df["dlogvol"] = np.log1p(df["Volume"]).diff()          # log1p: zero-volume days stay finite
    df["range_pct"] = (df["High"] - df["Low"]) / df["Close"]
    return df


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1.0)


def window_image(df: pd.DataFrame, end: int) -> np.ndarray:
    """(3, n_scales, WIN) CWT magnitude for the window ending at row `end` (inclusive)."""
    out = []
    for c in CHANNELS:
        x = df[c].to_numpy()[end - WIN + 1:end + 1]
        assert not np.isnan(x).any(), f"NaN in window {c} ending at row {end}"
        coef, _ = pywt.cwt(_z(x), SCALES, WAVELET)
        out.append(np.abs(coef))
    return np.stack(out).astype(np.float32)


def build_all(ticker: str):
    """Returns (df, X, valid_idx): images for every row with a full, NaN-free window."""
    df = load_series(ticker)
    first = WIN  # row 0 has NaN return/dlogvol, so the first full window ends at row WIN
    idx = np.arange(first, len(df))
    X = np.stack([window_image(df, i) for i in idx])
    return df, X, idx


def select_samples(df: pd.DataFrame, idx: np.ndarray, mode: str = "team") -> dict:
    """Boolean masks (over `idx`) for train/val/test. Rows must be consecutive in df."""
    split = df["split"].to_numpy()[idx]
    masks = {s: split == s for s in ("train", "val", "test")}
    if mode == "strict":
        for s in ("train", "val"):                      # drop the last WIN-1 samples of train and val
            pos = np.where(masks[s])[0]
            masks[s][pos[-(WIN - 1):]] = False
    elif mode != "team":
        raise ValueError(mode)
    return masks
