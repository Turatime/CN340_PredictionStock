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

    full_csv = os.path.join(DATA_DIR, f"{ticker}_full_2021_2026.csv")
    df_raw = pd.read_csv(full_csv)

    tick_size = 1.00 if ticker == "ADVANC" else 0.50
    df_all = build_next_day_features(df_raw, tick_size=tick_size)

    # ใช้กรอบ Walk-Forward Fold 1 Train Window (2021–2023) แบ่ง Inner Train (80%) และ Inner Val (20%)
    df_f1_tr = df_all[(df_all['Date'] >= '2021-01-01') & (df_all['Date'] <= '2023-12-31')].copy()
    split_idx = int(len(df_f1_tr) * 0.8)
    df_train = df_f1_tr.iloc[:split_idx]
    df_val = df_f1_tr.iloc[split_idx:]

    feature_cols = get_feature_columns(ticker).copy()
    output_path = os.path.join(PLOTS_DIR, f"{ticker}_rfe_importance_efficiency.png")

    return plot_rfe_importance_efficiency(df_train, df_val, feature_cols, ticker, output_path)


if __name__ == "__main__":
    for t in ["ADVANC", "KBANK"]:
        run_feature_selection_task3_next_day(t)
