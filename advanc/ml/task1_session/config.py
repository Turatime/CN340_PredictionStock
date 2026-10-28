"""Settings for Task 1 (session close): two forecasts per trading day for ADVANC.

Round "morning": after the close of day d, forecast the morning-session close (last
trade before 12:30) of the next trading day. Must be sent before 09:30.
Round "afternoon": after the morning session of day d, forecast the official close
of day d. Must be sent before 13:00.
"""
from pathlib import Path

TICKER = "ADVANC"
TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = TASK_DIR / "results"
TZ = "Asia/Bangkok"

ROUNDS = ("morning", "afternoon")
MORNING_LAST_BAR = "12:00"  # the 1h bar 12:00-12:30 closes the morning session

# The last 60 trading days (about 3 months) are test, the 60 before are val, the rest train.
N_TEST_DAYS = 60
N_VAL_DAYS = 60
CV_FOLDS = 3
RANDOM_STATE = 0
TARGET_SCALE = 1e4  # models learn the return from the base price in basis points
