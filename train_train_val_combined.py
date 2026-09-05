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

from src.features import build_feature_pipeline, FEATURE_COLUMNS, get_stock_feature_columns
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

    # 4. เตรียมตัวแปรต้น (X) และตัวแปรตาม (Y) ด้วย Stock-Specific Feature Columns
    feature_cols = get_stock_feature_columns(ticker)
    print(f" 🎯 Stock-Specific Selected Features ({len(feature_cols)} features): {feature_cols}")
    X_train_val = df_combined[feature_cols]
    X_test = df_test[feature_cols]

    # 5. Fit Scaler ด้วยข้อมูลรวม Train + Validation
    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val.values)
    X_test_scaled = scaler.transform(X_test.values)

    all_models = get_model_instances(ticker=ticker)
    results_val_retrained = {}
    fitted_models = {}

    # ----------------------------------------------------
    # Task 1: Y_Price (Regression via Return % Prediction)
    # ----------------------------------------------------
    print("\n--- Training Task 1: Y_Price (Regression via Return %) on Train+Val ---")
    y_tv_p_ret = df_combined['Y_Price_Return']
    y_test_p = df_test['Y_Price']
    close_prev_test = df_test['Close_prev']

    task1_results = {}
    fitted_p_dict = {}

    for name, model in all_models['Y_Price'].items():
        X_tr = X_train_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_train_val
        X_ts = X_test_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_test
        
        model.fit(X_tr, y_tv_p_ret)
        fitted_p_dict[name] = model
        pred_p_ret = model.predict(X_ts)
        pred_price = close_prev_test * (1.0 + pred_p_ret)
        rmse = np.sqrt(mean_squared_error(y_test_p, pred_price))
        task1_results[name] = round(rmse, 4)

    results_val_retrained['Y_Price (Test RMSE ↓)'] = task1_results
    best_p = min(task1_results, key=task1_results.get)
    fitted_models['Y_Price'] = (best_p, fitted_p_dict[best_p])

    # ----------------------------------------------------
    # Task 2: Y_Direction (Classification Up/Down)
    # ----------------------------------------------------
    print("--- Training Task 2: Y_Direction (Classification) on Train+Val ---")
    y_tv_d = df_combined['Y_Direction']
    y_test_d = df_test['Y_Direction']

    task2_results = {}
    fitted_d_dict = {}

    for name, model in all_models['Y_Direction'].items():
        X_tr = X_train_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_train_val
        X_ts = X_test_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_test

        model.fit(X_tr, y_tv_d)
        fitted_d_dict[name] = model
        preds = model.predict(X_ts)
        if name == 'ANN':
            preds = np.round(preds).astype(int)
        acc = accuracy_score(y_test_d, preds) * 100
        task2_results[name] = round(acc, 2)

    results_val_retrained['Y_Direction (Test Accuracy % ↑)'] = task2_results
    best_d = max(task2_results, key=task2_results.get)
    fitted_models['Y_Direction'] = (best_d, fitted_d_dict[best_d])

    # ----------------------------------------------------
    # Task 3: Y_EvenOdd (Classification Even/Odd)
    # ----------------------------------------------------
    print("--- Training Task 3: Y_EvenOdd (Classification) on Train+Val ---")
    y_tv_eo = df_combined['Y_EvenOdd']
    y_test_eo = df_test['Y_EvenOdd']

    task3_results = {}
    fitted_eo_dict = {}

    for name, model in all_models['Y_EvenOdd'].items():
        X_tr = X_train_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_train_val
        X_ts = X_test_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_test

        model.fit(X_tr, y_tv_eo)
        fitted_eo_dict[name] = model
        preds = model.predict(X_ts)
        if name == 'ANN':
            preds = np.round(preds).astype(int)
        acc = accuracy_score(y_test_eo, preds) * 100
        task3_results[name] = round(acc, 2)

    results_val_retrained['Y_EvenOdd (Test Accuracy % ↑)'] = task3_results
    best_eo = max(task3_results, key=task3_results.get)
    fitted_models['Y_EvenOdd'] = (best_eo, fitted_eo_dict[best_eo])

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
        'feature_columns': feature_cols,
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
            'tick_size': 0.50
        },
        'KBANK': {
            'train_csv': 'data/KBANK_train_2021_2024.csv',
            'val_csv': 'data/KBANK_val_2025_Jan_Oct.csv',
            'test_csv': 'data/KBANK_test_2025_Nov_2026_Aug.csv',
            'tick_size': 1.00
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
