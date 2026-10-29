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
MORNING_END = "12:30"      # bars starting before this belong to the morning session
DAY_CLOSE_CUT = "16:30"    # "price at the Thai close" for world markets
# The morning round is sent before 09:30. World prices are read from bars that ended by
# 09:00, leaving room for the 15-minute delay of free data and the run itself.
MORNING_CUTOFF = "09:00"
AFTERNOON_CUTOFF = "12:30"

INTERVALS = ("1m", "5m", "15m", "30m", "1h")
MARKET = "SET50"                        # data/SET50_1h.csv
WORLD = {"spx": "SPX", "nk": "NI225", "hsi": "HSI"}  # data/<name>_1h.csv
# Sources of the "extra" feature group: E-mini S&P 500 futures (trade through the Asian
# day), USD/THB, and SET50 index futures on TFEX (trade until 16:55, after the spot close).
EXTRA = {"es": "ES1", "thb": "USDTHB", "fut": "S501"}  # data/<name>_1h.csv
DIVIDENDS = DATA_DIR / "dividends.csv"

# The last 60 trading days (about 3 months) are test, the 60 before are val, the rest train.
N_TEST_DAYS = 60
N_VAL_DAYS = 60
CV_FOLDS = 3
RANDOM_STATE = 0
TARGET_SCALE = 1e4  # models learn the return from the base price in basis points

# One split for every study from 2026-10-29 on (split.py). Every choice is made inside
# train, val only picks one finalist per round, test is run live with a frozen config
# (results/live/config.json). Before this, features and hyperparameters were chosen with
# data up to 2026-04-29 and judged on val days from 2026-02-03, so half of that val had
# been seen.
TRAIN_END = "2026-04-29"
VAL_END = "2026-10-28"
