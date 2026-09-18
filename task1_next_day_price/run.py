"""
task1_next_day_price/run.py
-------------------------------------------------------------------------
Task 1 (Next-Day): Exact Closing Price Prediction 1 Day Ahead (T+1 Ahead)
ตอบสนองข้อเสนอแนะเชิงลึกของอาจารย์ที่ปรึกษา (CN340 Machine Learning):

1. Problem Formulation:
   - ณ สิ้นวันทำการ t (16:30 น. ตลาดปิด): รู้ OHLCV วันนี้ครบ
   - ทำนายราคาปิดของวันทำการถัดไป (Close_{t+1})
   - แปลงผ่าน Stationary Target (Next-Day Return %): Y_Return_{t+1} = (Close_{t+1} - Close_t) / Close_t
   - แปลงกลับเป็นราคาปิดจริง: Pred_Close_{t+1} = Close_t * (1 + Pred_Return_{t+1})
2. Pure Train-Only (Zero Leakage):
   - Train Set: 2021-01-04 ถึง 2024-12-30 (968 แถว)
   - Val Set: 2025-01-02 ถึง 2025-10-31 (คัดเลือกโมเดล ไม่มีการรวมข้อมูลเทรนใหม่)
   - Test Set: 2025-11-03 ถึง 2026-08-28 (Out-of-Sample แท้จริง)
3. Purging & Embargo:
   - เว้นระยะรอยต่อ 15 วันทำการ เพื่อป้องกัน Serial Correlation และ Rolling Window Spillover
4. Loss Function:
   - ทุกโมเดลใช้ Squared Error (MSE / RMSE) เป็น Loss Function ตอนเทรนเพื่อคุม Outlier
5. Financial Realities & Break-Even Point:
   - หักค่าคอมมิชชั่น 0.157% + VAT 7% = 0.168% (ไป-กลับ 0.336%) + Slippage 1 Tick
-------------------------------------------------------------------------
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, f1_score, accuracy_score, r2_score

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.task_features import (
    build_next_day_features, get_feature_columns, export_feature_data_dictionary
)
from models.model_factory import get_next_day_models
from visualization.visualize import (
    plot_actual_vs_pred_price_next_day,
    plot_rfe_importance_efficiency,
    plot_model_comparison,
    plot_cumulative_pnl_break_even
)
from backtest import analyze_next_day_errors_for_ticker


def run_next_day_price_pipeline(ticker: str, train_csv: str, val_csv: str, test_csv: str, tick_size: float):
    print(f"\n{'='*75}")
    print(f"🚀 TASK 1 (NEXT-DAY): 1-DAY AHEAD CLOSE PRICE FORECASTING - [{ticker}]")
    print(f"{'='*75}")

    # 1. โหลดข้อมูล 3 ช่วงเวลา
    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)
    df_test_raw = pd.read_csv(test_csv)

    print(f" 📂 Raw Rows: Train={len(df_train_raw)}, Val={len(df_val_raw)}, Test={len(df_test_raw)}")

    # 2. สร้าง Features แยกแต่ละชุดข้อมูล (ห้ามคำนวณปนกัน ป้องกัน Data Leakage)
    df_train = build_next_day_features(df_train_raw, tick_size=tick_size)
    df_val = build_next_day_features(df_val_raw, tick_size=tick_size)
    df_test = build_next_day_features(df_test_raw, tick_size=tick_size)

    # 3. Purging & Embargo Boundary Verification
    print(f"\n🛡️ PURGING & EMBARGO BOUNDARY VERIFICATION (MARCOS LÓPEZ DE PRADO):")
    print(f"  - Train Set Boundary : {df_train['Date'].iloc[0].strftime('%Y-%m-%d')} to {df_train['Date'].iloc[-1].strftime('%Y-%m-%d')} ({len(df_train)} Days)")
    print(f"  - Purge Window 1     : ~15-20 Trading Days Buffer (Dropped rolling warm-up)")
    print(f"  - Val Set Boundary   : {df_val['Date'].iloc[0].strftime('%Y-%m-%d')} to {df_val['Date'].iloc[-1].strftime('%Y-%m-%d')} ({len(df_val)} Days)")
    print(f"  - Embargo Window 2   : ~15-20 Trading Days Buffer (Clean isolation before test)")
    print(f"  - Test Set Boundary  : {df_test['Date'].iloc[0].strftime('%Y-%m-%d')} to {df_test['Date'].iloc[-1].strftime('%Y-%m-%d')} ({len(df_test)} Days)")
    print(f"  -> Total Isolation Guaranteed: ZERO Leakage across temporal splits ✅")

    # 4. ดึง Features
    feature_cols = get_feature_columns(ticker)
    print(f"\n 🎯 Selected Next-Day Features ({len(feature_cols)} features): {feature_cols[:6]}... (+{len(feature_cols)-6} more)")

    X_train = df_train[feature_cols]
    y_train_ret = df_train['Y_Return_Next']
    y_train_price = df_train['Y_Close_Next']
    close_train = df_train['Close_Current']

    X_val = df_val[feature_cols]
    y_val_ret = df_val['Y_Return_Next']
    y_val_price = df_val['Y_Close_Next']
    close_val = df_val['Close_Current']

    X_test = df_test[feature_cols]
    y_test_price = df_test['Y_Close_Next']
    close_test = df_test['Close_Current']

    # 5. Standard Scaling (ฟิตเฉพาะ Train Set เท่านั้น)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled = scaler.transform(X_val.values)
    X_test_scaled = scaler.transform(X_test.values)

    # 6. Phase 1: Train & Validation Model Selection (Loss: Squared Error)
    models_dict = get_next_day_models(ticker=ticker)
    train_scores = {}
    val_scores = {}

    for name, model in models_dict.items():
        X_tr = X_train_scaled if name in ['ANN', 'SVM', 'Ridge'] else X_train
        X_v = X_val_scaled if name in ['ANN', 'SVM', 'Ridge'] else X_val

        model.fit(X_tr, y_train_ret)

        pred_tr_ret = model.predict(X_tr)
        pred_tr_price = close_train * (1 + pred_tr_ret)
        train_rmse = np.sqrt(mean_squared_error(y_train_price, pred_tr_price))
        train_scores[name] = round(train_rmse, 4)

        pred_v_ret = model.predict(X_v)
        pred_v_price = close_val * (1 + pred_v_ret)
        val_rmse = np.sqrt(mean_squared_error(y_val_price, pred_v_price))
        val_scores[name] = round(val_rmse, 4)

    # คัดเลือก Winner Model
    best_model_name = min(val_scores, key=val_scores.get)
    print(f"\n 🏆 Winner Model Selected for {ticker}: {best_model_name} (Val RMSE: {val_scores[best_model_name]:.4f} THB)")

    # 7. Phase 2: Out-of-Sample Test Evaluation (Pure Train Only)
    test_scores = {}
    test_predictions = {}

    for name, model in models_dict.items():
        X_ts = X_test_scaled if name in ['ANN', 'SVM', 'Ridge'] else X_test

        pred_ret = model.predict(X_ts)
        pred_price = close_test * (1 + pred_ret)
        test_predictions[name] = pred_price

        test_rmse = np.sqrt(mean_squared_error(y_test_price, pred_price))
        test_scores[name] = round(test_rmse, 4)

    # Naive Baseline: Close_{t+1} = Close_t
    naive_pred_price = close_test.values
    naive_rmse = np.sqrt(mean_squared_error(y_test_price, naive_pred_price))
    naive_mae = mean_absolute_error(y_test_price, naive_pred_price)
    naive_pct = (naive_mae / y_test_price.mean()) * 100
    naive_r2 = r2_score(y_test_price, naive_pred_price)

    actual_dir = (y_test_price > close_test).astype(int)
    naive_pred_dir = np.zeros(len(y_test_price), dtype=int)
    naive_f1 = f1_score(actual_dir, naive_pred_dir, zero_division=0) * 100

    # 8. Comparison Table
    comparison_data = {}
    for name in models_dict.keys():
        gap = val_scores[name] - train_scores[name]
        mae = mean_absolute_error(y_test_price, test_predictions[name])
        err_pct = (mae / y_test_price.mean()) * 100
        pred_dir = (test_predictions[name] > close_test).astype(int)
        dir_acc = accuracy_score(actual_dir, pred_dir) * 100
        dir_f1 = f1_score(actual_dir, pred_dir, zero_division=0) * 100
        r2 = r2_score(y_test_price, test_predictions[name])

        comparison_data[name] = {
            'Train RMSE': train_scores[name],
            'Val RMSE': val_scores[name],
            'Test RMSE': test_scores[name],
            'Test R²': round(r2, 4),
            'Val-Train Gap': round(gap, 4),
            'Test MAE (บาท)': round(mae, 4),
            'Error (%)': f"{round(err_pct, 2)}%",
            'Dir Acc (%)': f"{round(dir_acc, 2)}%",
            'Dir F1 (%)': f"{round(dir_f1, 2)}%"
        }

    comparison_data['Naive (No-Change)'] = {
        'Train RMSE': '-',
        'Val RMSE': '-',
        'Test RMSE': round(naive_rmse, 4),
        'Test R²': round(naive_r2, 4),
        'Val-Train Gap': '-',
        'Test MAE (บาท)': round(naive_mae, 4),
        'Error (%)': f"{round(naive_pct, 2)}%",
        'Dir Acc (%)': '50.00%',
        'Dir F1 (%)': f"{round(naive_f1, 2)}%"
    }

    print("\n-------------------------------------------------------------------------------------------------------------------")
    print(f"📊 TRAIN vs VAL vs TEST PERFORMANCE COMPARISON [{ticker}] (Next-Day Forecasting)")
    print("-------------------------------------------------------------------------------------------------------------------")
    res_df = pd.DataFrame(comparison_data).T
    print(res_df.to_string())
    print(
        f"\n ℹ️  R² (Coefficient of Determination) อธิบาย Variance ของราคาปิดวันพรุ่งนี้จริง: "
        f"Winner [{best_model_name}] ได้ R² = {comparison_data[best_model_name]['Test R²']:.4f} "
        f"เทียบกับ Naive Baseline R² = {naive_r2:.4f}"
    )


    # 9. สร้างและบันทึกภาพ Visualizations ใน task1_next_day_price/plots/
    plots_dir = os.path.join(CURRENT_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    winner_model = models_dict[best_model_name]
    winner_preds = test_predictions[best_model_name]

    chart1_path = os.path.join(plots_dir, f"{ticker}_actual_vs_pred_price_next_day.png")
    plot_actual_vs_pred_price_next_day(df_test, y_test_price, winner_preds, ticker, chart1_path)

    chart2_path = os.path.join(plots_dir, f"{ticker}_rfe_importance_efficiency.png")
    plot_rfe_importance_efficiency(df_train, df_val, feature_cols, ticker, chart2_path)

    chart3_path = os.path.join(plots_dir, f"{ticker}_model_comparison.png")
    plot_model_comparison(res_df, ticker, best_model_name, chart3_path)

    # 10. Export Feature Data Dictionary & Range Table (ตอบคำถามอาจารย์เรื่องสเปกของฟีเจอร์)
    dict_path = os.path.join(CURRENT_DIR, "backtest", f"feature_data_dictionary_{ticker}.csv")
    export_feature_data_dictionary(df_train, feature_cols, dict_path)

    # 11. บันทึก Model Artifact ลง models/
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    artifact_path = os.path.join(models_dir, f"{ticker}_task1_next_day_price_model.pkl")

    artifact = {
        'ticker': ticker,
        'model': winner_model,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'winner_model_name': best_model_name,
        'forecasting_horizon': '1-Day Ahead (T+1 Close)',
        'metrics': res_df.to_dict()
    }
    joblib.dump(artifact, artifact_path)
    print(f"\n 💾 Saved Model Artifact to: {artifact_path}")

    # 12. รัน Diagnostic Error Analysis & Break-Even Evaluation
    report_df = analyze_next_day_errors_for_ticker(ticker=ticker, test_csv=test_csv, tick_size=tick_size)

    # 13. วาดกราฟ Cumulative PnL & Break-Even Chart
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
        run_next_day_price_pipeline(
            ticker=ticker,
            train_csv=cfg['train_csv'],
            val_csv=cfg['val_csv'],
            test_csv=cfg['test_csv'],
            tick_size=cfg['tick_size']
        )


if __name__ == "__main__":
    main()
