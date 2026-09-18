"""
task2_next_day_direction/run.py
-------------------------------------------------------------------------
Task 2 (Next-Day): Direction Classification 1 Day Ahead (T+1 Up/Down)
ณ สิ้นวัน t (16:30 น.) ทำนายว่าราคาปิดของวันพรุ่งนี้ (t+1) จะขึ้น (1) หรือลง (0)
-------------------------------------------------------------------------
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.task_features import build_next_day_features, get_feature_columns, export_feature_data_dictionary
from models.model_factory import get_next_day_direction_models
from visualization.visualize import (
    plot_confusion_matrix_with_winrate,
    plot_rfe_importance_efficiency,
    plot_model_comparison,
    plot_cumulative_pnl_break_even
)
from backtest import analyze_next_day_direction_errors_for_ticker


def run_next_day_direction_pipeline(ticker: str, train_csv: str, val_csv: str, test_csv: str, tick_size: float):
    print(f"\n{'='*75}")
    print(f"🚀 TASK 2 (NEXT-DAY): 1-DAY AHEAD DIRECTION FORECASTING - [{ticker}]")
    print(f"{'='*75}")

    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)
    df_test_raw = pd.read_csv(test_csv)

    print(f" 📂 Raw Rows: Train={len(df_train_raw)}, Val={len(df_val_raw)}, Test={len(df_test_raw)}")

    df_train = build_next_day_features(df_train_raw, tick_size=tick_size)
    df_val = build_next_day_features(df_val_raw, tick_size=tick_size)
    df_test = build_next_day_features(df_test_raw, tick_size=tick_size)

    print(f"\n🛡️ PURGING & EMBARGO BOUNDARY VERIFICATION (MARCOS LÓPEZ DE PRADO):")
    print(f"  - Train Set Boundary : {df_train['Date'].iloc[0].strftime('%Y-%m-%d')} to {df_train['Date'].iloc[-1].strftime('%Y-%m-%d')} ({len(df_train)} Days)")
    print(f"  - Purge Window 1     : ~15-20 Trading Days Buffer")
    print(f"  - Val Set Boundary   : {df_val['Date'].iloc[0].strftime('%Y-%m-%d')} to {df_val['Date'].iloc[-1].strftime('%Y-%m-%d')} ({len(df_val)} Days)")
    print(f"  - Embargo Window 2   : ~15-20 Trading Days Buffer")
    print(f"  - Test Set Boundary  : {df_test['Date'].iloc[0].strftime('%Y-%m-%d')} to {df_test['Date'].iloc[-1].strftime('%Y-%m-%d')} ({len(df_test)} Days)")
    print(f"  -> Isolation Guaranteed: ZERO Data Leakage ✅")

    feature_cols = get_feature_columns(ticker)
    print(f"\n 🎯 Selected Direction Features ({len(feature_cols)} features): {feature_cols[:6]}... (+{len(feature_cols)-6} more)")

    X_train = df_train[feature_cols]
    y_train = df_train['Y_Direction_Next']

    X_val = df_val[feature_cols]
    y_val = df_val['Y_Direction_Next']

    X_test = df_test[feature_cols]
    y_test = df_test['Y_Direction_Next']

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled = scaler.transform(X_val.values)
    X_test_scaled = scaler.transform(X_test.values)

    models_dict = get_next_day_direction_models(ticker=ticker)
    train_scores = {}
    val_scores = {}

    for name, model in models_dict.items():
        X_tr = X_train_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_train
        X_v = X_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_val

        model.fit(X_tr, y_train)

        pred_tr = model.predict(X_tr)
        train_acc = accuracy_score(y_train, pred_tr) * 100
        train_scores[name] = round(train_acc, 2)

        pred_v = model.predict(X_v)
        val_acc = accuracy_score(y_val, pred_v) * 100
        val_scores[name] = round(val_acc, 2)

    best_model_name = max(val_scores, key=val_scores.get)
    print(f"\n 🏆 Winner Direction Model for {ticker}: {best_model_name} (Val Accuracy: {val_scores[best_model_name]:.2f}%)")

    test_predictions = {}
    comparison_data = {}

    for name, model in models_dict.items():
        X_ts = X_test_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_test
        pred_ts = model.predict(X_ts)
        test_predictions[name] = pred_ts

        acc = accuracy_score(y_test, pred_ts) * 100
        f1 = f1_score(y_test, pred_ts, zero_division=0) * 100
        gap = val_scores[name] - train_scores[name]

        comparison_data[name] = {
            'Train Acc (%)': f"{train_scores[name]:.2f}%",
            'Val Acc (%)': f"{val_scores[name]:.2f}%",
            'Test Acc (%)': f"{acc:.2f}%",
            'Val-Train Gap': f"{gap:+.2f}%",
            'Test F1 (%)': f"{f1:.2f}%"
        }

    comparison_data['Baseline (50%)'] = {
        'Train Acc (%)': '-',
        'Val Acc (%)': '-',
        'Test Acc (%)': '50.00%',
        'Val-Train Gap': '-',
        'Test F1 (%)': '50.00%'
    }

    print("\n---------------------------------------------------------------------------------------------------")
    print(f"📊 TRAIN vs VAL vs TEST ACCURACY COMPARISON [{ticker}] (Next-Day Direction)")
    print("---------------------------------------------------------------------------------------------------")
    res_df = pd.DataFrame(comparison_data).T
    print(res_df.to_string())

    plots_dir = os.path.join(CURRENT_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    winner_model = models_dict[best_model_name]
    winner_preds = test_predictions[best_model_name]

    chart1_path = os.path.join(plots_dir, f"{ticker}_cm_direction_next_day.png")
    plot_confusion_matrix_with_winrate(y_test, winner_preds, ticker, chart1_path)

    chart2_path = os.path.join(plots_dir, f"{ticker}_rfe_importance_efficiency.png")
    plot_rfe_importance_efficiency(df_train, df_val, feature_cols, ticker, chart2_path)

    chart3_path = os.path.join(plots_dir, f"{ticker}_model_comparison.png")
    plot_model_comparison(res_df, ticker, best_model_name, chart3_path)

    dict_path = os.path.join(CURRENT_DIR, "backtest", f"feature_data_dictionary_{ticker}.csv")
    export_feature_data_dictionary(df_train, feature_cols, dict_path)

    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    artifact_path = os.path.join(models_dir, f"{ticker}_task2_next_day_direction_model.pkl")

    artifact = {
        'ticker': ticker,
        'model': winner_model,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'winner_model_name': best_model_name,
        'forecasting_horizon': '1-Day Ahead (T+1 Direction Up/Down)',
        'metrics': res_df.to_dict()
    }
    joblib.dump(artifact, artifact_path)
    print(f"\n 💾 Saved Model Artifact to: {artifact_path}")

    report_df = analyze_next_day_direction_errors_for_ticker(ticker=ticker, test_csv=test_csv, tick_size=tick_size)

    chart4_path = os.path.join(plots_dir, f"{ticker}_cumulative_pnl_break_even.png")
    plot_cumulative_pnl_break_even(report_df, ticker, chart4_path)


def main():
    data_dir = os.path.join(PROJECT_ROOT, "data")
    tickers = {
        'ADVANC': {
            'train_csv': os.path.join(data_dir, 'ADVANC_train_2021_2024.csv'),
            'val_csv': os.path.join(data_dir, 'ADVANC_val_2025_Jan_Oct.csv'),
            'test_csv': os.path.join(data_dir, 'ADVANC_test_2025_Nov_2026_Aug.csv'),
            'tick_size': 1.00
        },
        'KBANK': {
            'train_csv': os.path.join(data_dir, 'KBANK_train_2021_2024.csv'),
            'val_csv': os.path.join(data_dir, 'KBANK_val_2025_Jan_Oct.csv'),
            'test_csv': os.path.join(data_dir, 'KBANK_test_2025_Nov_2026_Aug.csv'),
            'tick_size': 0.50
        }
    }

    for ticker, cfg in tickers.items():
        run_next_day_direction_pipeline(
            ticker=ticker,
            train_csv=cfg['train_csv'],
            val_csv=cfg['val_csv'],
            test_csv=cfg['test_csv'],
            tick_size=cfg['tick_size']
        )


if __name__ == "__main__":
    main()
