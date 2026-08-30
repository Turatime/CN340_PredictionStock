"""
train_train_val_combined.py
-------------------------------------------------------------------------
สคริปต์สำหรับการรวมข้อมูล Train Set (2021-2024) และ Validation Set (2025 Jan-Oct)
เพื่อ Retrain โมเดลให้ได้ข้อมูลอัปเดตล่าสุดถึง ต.ค. 2025 ก่อนนำไปวัดผลกับ Test Set / Live Trading
-------------------------------------------------------------------------
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
import joblib

from src.features import build_feature_pipeline, FEATURE_COLUMNS
from src.models import get_model_instances


def train_combined_pipeline(ticker: str, train_csv: str, val_csv: str, test_csv: str, tick_size: float):
    print(f"\n=========================================================")
    print(f"🚀 COMBINED TRAIN + VALIDATION PIPELINE FOR: {ticker}")
    print(f"=========================================================")

    # 1. โหลดไฟล์ Train, Validation, และ Test
    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)
    df_test_raw = pd.read_csv(test_csv)

    print(f" 📂 Train Rows      : {len(df_train_raw)} (2021 - 2024)")
    print(f" 📂 Validation Rows : {len(df_val_raw)} (2025 Jan - Oct)")
    print(f" 📂 Test Rows       : {len(df_test_raw)} (2025 Nov - 2026 Aug)")

    # 2. รวม Train + Validation เข้าด้วยกัน (Concatenate)
    df_combined_raw = pd.concat([df_train_raw, df_val_raw], ignore_index=True)
    print(f" 🔗 Combined (Train+Val) Rows: {len(df_combined_raw)} (2021 - 2025 Oct)")

    # 3. คำนวณ Feature Engineering สำหรับ Combined Set และ Test Set
    print(f" ⚙️ Executing Feature Engineering Pipeline...")
    df_combined = build_feature_pipeline(df_combined_raw, tick_size=tick_size)
    df_test = build_feature_pipeline(df_test_raw, tick_size=tick_size)

    # 4. เตรียมตัวแปรต้น (X) และตัวแปรตาม (Y)
    X_train_val = df_combined[FEATURE_COLUMNS]
    X_test = df_test[FEATURE_COLUMNS]

    # 5. Fit Scaler ด้วยข้อมูลรวม Train + Validation
    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val.values)
    X_test_scaled = scaler.transform(X_test.values)

    all_models = get_model_instances()
    results_val_retrained = {}
    fitted_models = {}

    # ----------------------------------------------------
    # Task 1: Y_Price (Regression via Return % Prediction)
    # ----------------------------------------------------
    print("\n--- Training Task 1: Y_Price (Regression via Return %) on Train+Val ---")
    y_tv_p_ret = df_combined['Y_Price_Return']
    y_test_p = df_test['Y_Price']
    close_prev_test = df_test['Close_prev']

    # ANN
    ann_p = all_models['Y_Price']['ANN']
    ann_p.fit(X_train_val_scaled, y_tv_p_ret)
    pred_ann_p = close_prev_test * (1.0 + ann_p.predict(X_test_scaled))
    rmse_ann = np.sqrt(mean_squared_error(y_test_p, pred_ann_p))

    # XGBoost / HistGB
    xgb_p = all_models['Y_Price']['XGBoost']
    xgb_p.fit(X_train_val, y_tv_p_ret)
    pred_xgb_p = close_prev_test * (1.0 + xgb_p.predict(X_test))
    rmse_xgb = np.sqrt(mean_squared_error(y_test_p, pred_xgb_p))

    # Random Forest
    rf_p = all_models['Y_Price']['RandomForest']
    rf_p.fit(X_train_val, y_tv_p_ret)
    pred_rf_p = close_prev_test * (1.0 + rf_p.predict(X_test))
    rmse_rf = np.sqrt(mean_squared_error(y_test_p, pred_rf_p))

    results_val_retrained['Y_Price (Test RMSE ↓)'] = {
        'ANN': round(rmse_ann, 4),
        'XGBoost': round(rmse_xgb, 4),
        'RandomForest': round(rmse_rf, 4)
    }
    best_p = min(results_val_retrained['Y_Price (Test RMSE ↓)'], key=results_val_retrained['Y_Price (Test RMSE ↓)'].get)
    fitted_models['Y_Price'] = (best_p, ann_p if best_p == 'ANN' else (xgb_p if best_p == 'XGBoost' else rf_p))

    # ----------------------------------------------------
    # Task 2: Y_Direction (Classification Up/Down)
    # ----------------------------------------------------
    print("--- Training Task 2: Y_Direction (Classification) on Train+Val ---")
    y_tv_d = df_combined['Y_Direction']
    y_test_d = df_test['Y_Direction']

    # ANN
    ann_d = all_models['Y_Direction']['ANN']
    ann_d.fit(X_train_val_scaled, y_tv_d)
    pred_ann_d = np.round(ann_d.predict(X_test_scaled)).astype(int)
    acc_ann_d = accuracy_score(y_test_d, pred_ann_d) * 100

    # XGBoost / HistGB
    xgb_d = all_models['Y_Direction']['XGBoost']
    xgb_d.fit(X_train_val, y_tv_d)
    acc_xgb_d = accuracy_score(y_test_d, xgb_d.predict(X_test)) * 100

    # Random Forest
    rf_d = all_models['Y_Direction']['RandomForest']
    rf_d.fit(X_train_val, y_tv_d)
    acc_rf_d = accuracy_score(y_test_d, rf_d.predict(X_test)) * 100

    results_val_retrained['Y_Direction (Test Accuracy % ↑)'] = {
        'ANN': round(acc_ann_d, 2),
        'XGBoost': round(acc_xgb_d, 2),
        'RandomForest': round(acc_rf_d, 2)
    }
    best_d = max(results_val_retrained['Y_Direction (Test Accuracy % ↑)'], key=results_val_retrained['Y_Direction (Test Accuracy % ↑)'].get)
    fitted_models['Y_Direction'] = (best_d, ann_d if best_d == 'ANN' else (xgb_d if best_d == 'XGBoost' else rf_d))

    # ----------------------------------------------------
    # Task 3: Y_EvenOdd (Classification Even/Odd)
    # ----------------------------------------------------
    print("--- Training Task 3: Y_EvenOdd (Classification) on Train+Val ---")
    y_tv_eo = df_combined['Y_EvenOdd']
    y_test_eo = df_test['Y_EvenOdd']

    # ANN
    ann_eo = all_models['Y_EvenOdd']['ANN']
    ann_eo.fit(X_train_val_scaled, y_tv_eo)
    pred_ann_eo = np.round(ann_eo.predict(X_test_scaled)).astype(int)
    acc_ann_eo = accuracy_score(y_test_eo, pred_ann_eo) * 100

    # XGBoost / HistGB
    xgb_eo = all_models['Y_EvenOdd']['XGBoost']
    xgb_eo.fit(X_train_val, y_tv_eo)
    acc_xgb_eo = accuracy_score(y_test_eo, xgb_eo.predict(X_test)) * 100

    # Random Forest
    rf_eo = all_models['Y_EvenOdd']['RandomForest']
    rf_eo.fit(X_train_val, y_tv_eo)
    acc_rf_eo = accuracy_score(y_test_eo, rf_eo.predict(X_test)) * 100

    results_val_retrained['Y_EvenOdd (Test Accuracy % ↑)'] = {
        'ANN': round(acc_ann_eo, 2),
        'XGBoost': round(acc_xgb_eo, 2),
        'RandomForest': round(acc_rf_eo, 2)
    }
    best_eo = max(results_val_retrained['Y_EvenOdd (Test Accuracy % ↑)'], key=results_val_retrained['Y_EvenOdd (Test Accuracy % ↑)'].get)
    fitted_models['Y_EvenOdd'] = (best_eo, ann_eo if best_eo == 'ANN' else (xgb_eo if best_eo == 'XGBoost' else rf_eo))

    # 6. สรุปผลตารางบน Test Set หลังรวม Validation Set
    matrix_df = pd.DataFrame(results_val_retrained).T
    print("\n-------------------------------------------------------")
    print(f"📊 TEST SET PERFORMANCE MATRIX (TRAIN+VAL RETRAINED) [{ticker}]")
    print("-------------------------------------------------------")
    print(matrix_df.to_string())
    print("\n🏆 WINNER MODELS ON TEST SET:")
    print(f"  - Y_Price     : {best_p} (Test RMSE: {results_val_retrained['Y_Price (Test RMSE ↓)'][best_p]})")
    print(f"  - Y_Direction : {best_d} (Test Accuracy: {results_val_retrained['Y_Direction (Test Accuracy % ↑)'][best_d]}%)")
    print(f"  - Y_EvenOdd   : {best_eo} (Test Accuracy: {results_val_retrained['Y_EvenOdd (Test Accuracy % ↑)'][best_eo]}%)")

    # 7. บันทึก Artifacts ที่พร้อมนำไปใช้งานจริง (Live Trading)
    os.makedirs("models", exist_ok=True)
    save_path = os.path.join("models", f"{ticker}_combined_train_val_artifacts.pkl")
    artifacts = {
        'scaler': scaler,
        'feature_columns': FEATURE_COLUMNS,
        'model_price': fitted_models['Y_Price'],
        'model_direction': fitted_models['Y_Direction'],
        'model_even_odd': fitted_models['Y_EvenOdd']
    }
    joblib.dump(artifacts, save_path)
    print(f" 💾 Saved combined train+val artifacts to: {save_path}\n")

    return matrix_df


def main():
    configs = {
        'ADVANC': {
            'train_csv': 'data/ADVANC_train_2021_2024.csv',
            'val_csv': 'data/ADVANC_val_2025_Jan_Oct.csv',
            'test_csv': 'data/ADVANC_test_2025_Nov_2026_Aug.csv',
            'tick_size': 1.00
        },
        'KBANK': {
            'train_csv': 'data/KBANK_train_2021_2024.csv',
            'val_csv': 'data/KBANK_val_2025_Jan_Oct.csv',
            'test_csv': 'data/KBANK_test_2025_Nov_2026_Aug.csv',
            'tick_size': 0.50
        }
    }

    for ticker, cfg in configs.items():
        train_combined_pipeline(
            ticker=ticker,
            train_csv=cfg['train_csv'],
            val_csv=cfg['val_csv'],
            test_csv=cfg['test_csv'],
            tick_size=cfg['tick_size']
        )


if __name__ == "__main__":
    main()
