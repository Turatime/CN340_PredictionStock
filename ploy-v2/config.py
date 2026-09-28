"""
Project-wide configuration for the CN340 stock prediction rewrite.

Data source: shared team dataset (Turatime/CN340), same train/val/test
date cutoffs as the rest of the team so results are directly comparable.
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
# ใน repo รวม (feat/deploy) ข้อมูลชุดเดียวกันอยู่ที่ <repo>/data/ ใช้ตรงนั้นถ้าไม่มี ploy-v2/data/raw
if not RAW_DATA_DIR.exists() and (PROJECT_ROOT.parent / "data").exists():
    RAW_DATA_DIR = PROJECT_ROOT.parent / "data"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# --- Tickers -------------------------------------------------------------
TICKERS = ["ADVANC", "KBANK"]

# --- Shared team train/val/test date cutoffs ------------------------------
# Must match the team's frozen split exactly so every teammate's model is
# evaluated on the same data.
START_DATE = "2021-01-01"
TRAIN_END = "2024-12-31"
VAL_END = "2025-10-31"
# Everything after VAL_END through the end of the data is the test set.

# --- Raw file naming -------------------------------------------------------
RAW_FILENAME_TEMPLATE = "{ticker}_full_2021_2026.csv"

# --- Target columns (already present in the shared raw data) --------------
TARGET_CLOSE_PRICE = "Target_Close_Price"
TARGET_UP_DOWN = "Target_Up_Down"
TARGET_EVEN_ODD = "Target_Even_Odd"

# --- Reproducibility -------------------------------------------------------
RANDOM_STATE = 42

# --- Columns to exclude from the feature set --------------------------------
# "Adj Close" is dropped because this shared dataset is already dividend-
# adjusted, so it is identical to "Close" (see stock_prediction_plan notes).
TARGET_COLS = [TARGET_CLOSE_PRICE, TARGET_UP_DOWN, TARGET_EVEN_ODD]
NON_FEATURE_COLS = ["Date", "Adj Close"] + TARGET_COLS

# --- MLP (neural network) hyperparameters, shared across all 3 tasks --------
MLP_HIDDEN_LAYERS = (32, 16)
MLP_ALPHA = 0.01
MLP_MAX_ITER = 1000

# --- XGBoost hyperparameters, shared across all 3 tasks ---------------------
XGB_N_ESTIMATORS = 200
XGB_MAX_DEPTH = 3
XGB_LEARNING_RATE = 0.05
