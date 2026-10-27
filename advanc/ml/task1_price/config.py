"""Constants for ADVANC ML Task 1 (price 15 minutes ahead)."""
from __future__ import annotations

from pathlib import Path

TICKER = "ADVANC"

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = TASK_DIR / "results"

TZ = "Asia/Bangkok"

INTERVALS = ("1m", "5m")
BAR_MINUTES = {"1m": 1, "5m": 5}

# Predict at the close of every bar inside a regular session, 15 minutes ahead.
# The target bar must be in the same session of the same day (no lunch break, no overnight).
HORIZON_MIN = 15
SESSIONS = (
    ("morning", "10:00", "12:30"),
    ("afternoon", "14:00", "16:30"),
)
SESSION_MINUTES = 150  # length of one regular session

# Day-based chronological split. The last trading days are the same for 1m and 5m,
# so both intervals are tested on the same 4 days.
N_TEST_DAYS = 4
N_VAL_DAYS = 4

# Day-blocked expanding folds inside the train days (feature selection and tuning).
CV_FOLDS = 3

RANDOM_STATE = 0
TARGET_SCALE = 1e4  # models learn the 15-minute return in basis points


def bars(minutes: int, interval: str) -> int:
    """Number of bars that covers `minutes` (at least one bar)."""
    return max(1, minutes // BAR_MINUTES[interval])
