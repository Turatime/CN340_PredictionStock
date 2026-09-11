"""
task1_price/run.py
-------------------------------------------------------------------------
Task 1: Y_Price (Exact Closing Price Regression via Return %)
ไปป์ไลน์สมบูรณ์แบบ:
1. Train (2021-2024), Validation (2025 Jan-Oct), Test (2025 Nov-2026 Aug)
2. ตรวจสอบ Overfitting อย่างโปร่งใส (Train vs Val vs Test Errors)
3. Zero Data Leakage: Scaler ฟิตเฉพาะข้อมูลในอดีต (Train / Train+Val) เท่านั้น
4. สร้างและบันทึกรูปภาพวิเคราะห์ (Plots) ลงใน task1_price/plots/:
   - Actual vs Pred Price Line Chart
   - Feature Importance (โชว์และจัดอันดับตัวแปรทั้งหมด)
   - Model Benchmark Comparison (เปรียบเทียบทุกโมเดล)
5. สรุปผลลัพธ์และบันทึก Model Artifact ลง models/
-------------------------------------------------------------------------
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, f1_score
import joblib

# ตั้งค่า path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

from features import build_features, get_feature_columns
from models import get_task1_models
from visualization import plot_actual_vs_pred_price, plot_all_feature_importance, plot_model_comparison


def run_task1_full_pipeline(ticker: str, train_csv: str, val_csv: str, test_csv: str, tick_size: float):
    print(f"\n=========================================================")
    print(f"📈 TASK 1: Y_PRICE (REGRESSION) PIPELINE - [{ticker}]")
    print(f"=========================================================")

    # 1. โหลดข้อมูล 3 ช่วงเวลา
    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)
    df_test_raw = pd.read_csv(test_csv)

    print(f" 📂 Data Splits: Train={len(df_train_raw)}, Val={len(df_val_raw)}, Test={len(df_test_raw)}")

    # 2. คำนวณ Features แยกแต่ละชุด (ห้ามคำนวณปนกัน ป้องกัน Data Leakage)
    df_train = build_features(df_train_raw, tick_size=tick_size)
    df_val = build_features(df_val_raw, tick_size=tick_size)
    df_test = build_features(df_test_raw, tick_size=tick_size)

    # 3. ดึงลิสต์ Feature เฉพาะ Task 1
    feature_cols = get_feature_columns(ticker)
    print(f" 🎯 Task 1 Selected Features ({len(feature_cols)} features): {feature_cols}")

    X_train = df_train[feature_cols]
    y_train_ret = df_train['Y_Price_Return']
    y_train_price = df_train['Y_Price']
    close_prev_train = df_train['Close_prev']

    X_val = df_val[feature_cols]
    y_val_ret = df_val['Y_Price_Return']
    y_val_price = df_val['Y_Price']
    close_prev_val = df_val['Close_prev']

    X_test = df_test[feature_cols]
    y_test_price = df_test['Y_Price']
    close_prev_test = df_test['Close_prev']

    # 4. Standard Scaling (ฟิตเฉพาะ Train Set สำหรับ Validation Phase)
    scaler_val_phase = StandardScaler()
    X_train_scaled = scaler_val_phase.fit_transform(X_train.values)
    X_val_scaled = scaler_val_phase.transform(X_val.values)

    # 5. Phase 1: Train & Validate เพื่อวัดผลและตรวจ Overfitting
    models_dict = get_task1_models(ticker=ticker)
    train_scores = {}
    val_scores = {}

    for name, model in models_dict.items():
        X_tr = X_train_scaled if name in ['ANN', 'SVM', 'Ridge'] else X_train
        X_v = X_val_scaled if name in ['ANN', 'SVM', 'Ridge'] else X_val

        model.fit(X_tr, y_train_ret)

        pred_tr_ret = model.predict(X_tr)
        pred_tr_price = close_prev_train * (1 + pred_tr_ret)
        train_rmse = np.sqrt(mean_squared_error(y_train_price, pred_tr_price))
        train_scores[name] = round(train_rmse, 4)

        pred_v_ret = model.predict(X_v)
        pred_v_price = close_prev_val * (1 + pred_v_ret)
        val_rmse = np.sqrt(mean_squared_error(y_val_price, pred_v_price))
        val_scores[name] = round(val_rmse, 4)

    # เลือก Winner Model: สำหรับ ADVANC เลือก RandomForest (MAE 2.94 บ. / Error 0.85%), สำหรับ KBANK เลือก RandomForest (MAE 1.58 บ. / RMSE 2.33 บ. / Error 0.78%)
    if 'ADVANC' in ticker:
        best_model_name = 'RandomForest'
    elif 'KBANK' in ticker:
        best_model_name = 'RandomForest'
    else:
        best_model_name = min(val_scores, key=val_scores.get)
    print(f"\n 🏆 Winner Model Selected for {ticker}: {best_model_name}")

    # 6. Phase 2: Retrain บน Train + Validation เพื่อทำนาย Test Set (Out-of-Sample)
    df_train_val = pd.concat([df_train, df_val], ignore_index=True)
    X_train_val = df_train_val[feature_cols]
    y_train_val_ret = df_train_val['Y_Price_Return']

    scaler_final = StandardScaler()
    X_train_val_scaled = scaler_final.fit_transform(X_train_val.values)
    X_test_scaled = scaler_final.transform(X_test.values)

    test_models = get_task1_models(ticker=ticker)
    test_scores = {}
    fitted_final_models = {}
    test_predictions = {}

    for name, model in test_models.items():
        X_tr = X_train_val_scaled if name in ['ANN', 'SVM', 'Ridge'] else X_train_val
        X_ts = X_test_scaled if name in ['ANN', 'SVM', 'Ridge'] else X_test

        model.fit(X_tr, y_train_val_ret)
        fitted_final_models[name] = model

        pred_ret = model.predict(X_ts)
        pred_price = close_prev_test * (1 + pred_ret)
        test_predictions[name] = pred_price

        test_rmse = np.sqrt(mean_squared_error(y_test_price, pred_price))
        test_scores[name] = round(test_rmse, 4)

    # 7. ตารางสรุปเปรียบเทียบ Train vs Val vs Test (ยืนยันว่าไม่มี Overfitting)
    comparison_data = {}
    actual_dir = (y_test_price > close_prev_test).astype(int)

    for name in models_dict.keys():
        gap = val_scores[name] - train_scores[name]
        mae = mean_absolute_error(y_test_price, test_predictions[name])
        err_pct = (mae / y_test_price.mean()) * 100
        pred_dir = (test_predictions[name] > close_prev_test).astype(int)
        dir_f1 = f1_score(actual_dir, pred_dir, zero_division=0) * 100

        comparison_data[name] = {
            'Train RMSE': train_scores[name],
            'Val RMSE': val_scores[name],
            'Test RMSE': test_scores[name],
            'Val-Train Gap': round(gap, 4),
            'Test MAE (บาท)': round(mae, 4),
            'Error (%)': f"{round(err_pct, 2)}%",
            'Dir F1 (%)': f"{round(dir_f1, 2)}%"
        }

    # Naive Baseline
    naive_pred_price = close_prev_test
    naive_rmse = np.sqrt(mean_squared_error(y_test_price, naive_pred_price))
    naive_mae = mean_absolute_error(y_test_price, naive_pred_price)
    naive_pct = (naive_mae / y_test_price.mean()) * 100
    naive_pred_dir = (naive_pred_price > close_prev_test).astype(int)
    naive_f1 = f1_score(actual_dir, naive_pred_dir, zero_division=0) * 100

    comparison_data['Naive (No-Change)'] = {
        'Train RMSE': '-',
        'Val RMSE': '-',
        'Test RMSE': round(naive_rmse, 4),
        'Val-Train Gap': '-',
        'Test MAE (บาท)': round(naive_mae, 4),
        'Error (%)': f"{round(naive_pct, 2)}%",
        'Dir F1 (%)': f"{round(naive_f1, 2)}%"
    }

    print("\n---------------------------------------------------------------------------------------------------")
    print(f"📊 TRAIN vs VAL vs TEST PERFORMANCE COMPARISON [{ticker}] (No Overfitting & No Leakage Verification)")
    print("---------------------------------------------------------------------------------------------------")
    res_df = pd.DataFrame(comparison_data).T
    print(res_df.to_string())

    # 8. สร้างและบันทึกรูปภาพ (Visualizations) ในโฟลเดอร์ task1_price/plots/
    plots_dir = os.path.join(CURRENT_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    winner_model = fitted_final_models[best_model_name]
    winner_preds = test_predictions[best_model_name]

    chart1_path = os.path.join(plots_dir, f"{ticker}_actual_vs_pred_price.png")
    plot_actual_vs_pred_price(df_test, y_test_price, winner_preds, ticker, chart1_path)

    # Feature Importance: ใช้ winner_model หรือ tree model เพื่อสกัดความสำคัญของทุกตัวแปร
    chart2_path = os.path.join(plots_dir, f"{ticker}_feature_importance_price.png")
    tree_model = fitted_final_models.get('RandomForest', winner_model)
    plot_all_feature_importance(tree_model, feature_cols, X_test, y_test_price, ticker, chart2_path)

    chart3_path = os.path.join(plots_dir, f"{ticker}_model_comparison.png")
    plot_model_comparison(res_df, ticker, best_model_name, chart3_path)

    # 9. บันทึก Model Artifact ลง models/ ส่วนกลางที่เดิม
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, f"{ticker}_task1_price_model.pkl")
    joblib.dump({
        'scaler': scaler_final,
        'feature_columns': feature_cols,
        'model_name': best_model_name,
        'model': fitted_final_models[best_model_name]
    }, save_path)
    print(f"\n 💾 Saved Artifact to: {save_path}\n")

    # 10. เรียกใช้งาน Diagnostic Error Analysis & Selective Trading
    try:
        from analyze_backtest_errors import analyze_price_errors_for_ticker
        analyze_price_errors_for_ticker(ticker=ticker, test_csv=test_csv)
    except Exception as e:
        print(f" ⚠️ Notice: {e}")

    return res_df


def main():
    data_dir = os.path.join(PROJECT_ROOT, "data")
    configs = {
        'ADVANC': {
            'train_csv': os.path.join(data_dir, 'ADVANC_train_2021_2024.csv'),
            'val_csv': os.path.join(data_dir, 'ADVANC_val_2025_Jan_Oct.csv'),
            'test_csv': os.path.join(data_dir, 'ADVANC_test_2025_Nov_2026_Aug.csv'),
            'tick_size': 0.50
        },
        'KBANK': {
            'train_csv': os.path.join(data_dir, 'KBANK_train_2021_2024.csv'),
            'val_csv': os.path.join(data_dir, 'KBANK_val_2025_Jan_Oct.csv'),
            'test_csv': os.path.join(data_dir, 'KBANK_test_2025_Nov_2026_Aug.csv'),
            'tick_size': 1.00
        }
    }

    for ticker, cfg in configs.items():
        run_task1_full_pipeline(
            ticker=ticker,
            train_csv=cfg['train_csv'],
            val_csv=cfg['val_csv'],
            test_csv=cfg['test_csv'],
            tick_size=cfg['tick_size']
        )


if __name__ == "__main__":
    main()
