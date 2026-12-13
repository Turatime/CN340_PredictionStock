"""Everything that is specific to this folder: Task 2 (up / not up), ADVANC.

Question: does the session close above its open? Two answers per trading day:
  morning    09:55-12:30, sent before 09:30
  afternoon  13:55-16:35, sent before 13:00
"""
from pathlib import Path

TICKER = "ADVANC"
# Which model is the answer that is sent: the one with the higher accuracy in results/scores.csv
SEND = {"morning": "ml", "afternoon": "ml"}

# ------------------------------------------------------------------ same for both stocks
TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parent
DATA_FILE = REPO_ROOT / "data" / f"{TICKER}_5m.csv"
MODEL_DIR = TASK_DIR / "model"
RESULTS_DIR = TASK_DIR / "results"
LIVE_DIR = RESULTS_DIR / "live"

TZ = "Asia/Bangkok"
SESSIONS = ("morning", "afternoon")
DATA_FROM = "2026-06-29"     # training history starts here
MIN_TRAIN = 35               # days before the first test day
MODEL_NAME = {"ml": "logreg", "cnn": "cnn"}
