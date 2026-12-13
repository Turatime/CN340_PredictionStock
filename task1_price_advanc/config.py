"""Everything that is specific to this folder: Task 1 (price), ADVANC.

Two forecasts per trading day:
  morning    price of the morning close (last trade before 12:30), sent before 09:30
  afternoon  official close of the day, sent before 13:00
"""
from pathlib import Path

TICKER = "ADVANC"
SECTOR = "ICT"                                   # sector index, data/ICT_1h.csv

# Best ML and best CNN setting of each round (184 development days, 20 Jan - 28 Oct 2026, 5 folds).
# Scores: results/scores.csv. ratio = RMSE / RMSE of sending the base price; lower is better.
ML_MODEL = {"morning": "HistGB", "afternoon": "HistGB"}
ML_WINDOW = {"morning": 60, "afternoon": None}   # training days for feature selection, None = all
CNN_WINDOW = {"morning": 125, "afternoon": 125}  # training days of the CNN
# CNN settings picked before each fold (only cnn/evaluate.py needs them; the live CNN uses the default)
CNN_FOLD_SETTINGS = {
    "morning": [{"head": "flat"}, {"train_on": "forecast"}, {"train_on": "forecast"}, {"head": "flat"},
                {"train_on": "forecast"}],
    "afternoon": [{"train_on": "forecast"}, {"train_on": "forecast"}, {"head": "flat"}, {"width": 8}, {}],
}
# ML price = base + lam * predicted move, rounded to the tick. 0 is not allowed (it would just send the base):
# the full move scored better than shrinking it on the 184 days. The CNN always uses its full move.
LAMBDAS = {"HistGB": (1.0,)}
# Which of the two is the answer that is sent
SEND = {"morning": "ml", "afternoon": "ml"}

# ------------------------------------------------------------------ same for both stocks
TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parent
DATA_DIR = REPO_ROOT / "data"
MODEL_DIR = TASK_DIR / "model"
RESULTS_DIR = TASK_DIR / "results"
LOG = RESULTS_DIR / "live" / "predictions.csv"

TZ = "Asia/Bangkok"
ROUNDS = ("morning", "afternoon")
MORNING_END = "12:30"       # bars starting before this belong to the morning session
DAY_CLOSE_CUT = "16:30"     # "price at the Thai close" for world markets
WORLD_CUTOFF = "09:00"      # morning round: world prices from bars that ended by 09:00
AFTERNOON_CUTOFF = "12:30"
DETAIL_INTERVAL = {"morning": "5m", "afternoon": "15m"}
MARKET = "SET50"
WORLD = {"spx": "SPX", "nk": "NI225", "hsi": "HSI", "es": "ES1", "thb": "USDTHB", "fut": "S501"}  # data/<name>_1h.csv
SYMBOLS = {TICKER: ["1h", "5m", "15m"], SECTOR: ["1h"], "SET50": ["1h"], "TFEX:S501!": ["1h"], "SP:SPX": ["1h"],
           "TVC:NI225": ["1h"], "TVC:HSI": ["1h"], "CME_MINI:ES1!": ["1h"], "FX_IDC:USDTHB": ["1h"]}   # TradingView names
TARGET_SCALE = 1e4          # models learn the move from the base price in basis points

REFIT_DAYS = 5              # a saved model is refitted after this many new trading days
