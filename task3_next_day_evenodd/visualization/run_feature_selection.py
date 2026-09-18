"""
task3_next_day_evenodd/visualization/run_feature_selection.py
-------------------------------------------------------------------------
Task 3 (Next-Day): Even/Odd Parity Classification 1 Day Ahead (T+1 Parity)
Feature Selection & Noise Pruning Pipeline (delegated to visualization module)
-------------------------------------------------------------------------
"""

import os
import sys
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PLOTS_DIR = os.path.join(TASK_DIR, "plots")

if TASK_DIR not in sys.path:
    sys.path.insert(0, TASK_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from features.task_features import build_next_day_features, get_feature_columns
from visualization import plot_rfe_importance_efficiency


def run_feature_selection_task3_next_day(ticker: str = "ADVANC"):
    print("=" * 78)
    print(f"🎲 [TASK 3 NEXT-DAY: EVEN/ODD] FEATURE SELECTION & PRUNING: [{ticker}]")
    print("=" * 78)

    train_csv = os.path.join(DATA_DIR, f"{ticker}_train_2021_2024.csv")
    val_csv = os.path.join(DATA_DIR, f"{ticker}_val_2025_Jan_Oct.csv")
    if not os.path.exists(val_csv):
        val_csv = os.path.join(DATA_DIR, f"{ticker}_val_2025_jan_oct.csv")

    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)

    tick_size = 1.00 if ticker == "ADVANC" else 0.50
    df_train = build_next_day_features(df_train_raw, tick_size=tick_size)
    df_val = build_next_day_features(df_val_raw, tick_size=tick_size)

    feature_cols = get_feature_columns(ticker).copy()
    output_path = os.path.join(PLOTS_DIR, f"{ticker}_rfe_importance_efficiency.png")

    return plot_rfe_importance_efficiency(df_train, df_val, feature_cols, ticker, output_path)


if __name__ == "__main__":
    for t in ["ADVANC", "KBANK"]:
        run_feature_selection_task3_next_day(t)
