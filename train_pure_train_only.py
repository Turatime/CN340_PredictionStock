"""
train_pure_train_only.py
-------------------------------------------------------------------------
สคริปต์สำหรับการโหลดเฉพาะไฟล์ Train ล้วนๆ:
  - data/ADVANC_train_2023_2025.csv
  - data/KBANK_train_2023_2025.csv

การทำงาน:
  1. โหลดเฉพาะไฟล์ Train (2023-2025) เท่านั้น ไม่แตะต้องไฟล์ Val หรือ Test
  2. คำนวณ 25 Technical Indicators ถึงเวลา 16:00 น. จากอดีตเฉพาะในไฟล์ Train
  3. Fit Scaler เฉพาะข้อมูล Train (ไม่มี Data Leakage 100%)
  4. เทรน 3 อัลกอริทึม (ANN, XGBoost/HistGB, Random Forest) สำหรับ 3 โจทย์
  5. สรุปตารางผลการเทรน 3x3 Matrix และเซฟโมเดลเก็บไว้ที่โฟลเดอร์ models/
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


def train_pure_stock_model(ticker: str, train_csv_path: str, tick_size: float):
    """
    โหลดและเทรนโมเดลเฉพาะจากไฟล์ Train ล้วนๆ (2023-2025)
    """
    print(f"\n=========================================================")
    print(f"📌 PURE TRAIN-ONLY PIPELINE FOR: {ticker}")
    print(f"  - Target CSV : {train_csv_path}")
    print(f"  - Strategy   : 100% Pure Training (No Val/Test Touch)")
    print(f"=========================================================")

    if not os.path.exists(train_csv_path):
        raise FileNotFoundError(f"❌ File not found: {train_csv_path}")

    # 1. โหลดเฉพาะไฟล์ Train CSV
    raw_df = pd.read_csv(train_csv_path)
    print(f" Loaded Train CSV: {len(raw_df)} rows, Date Range: {raw_df['Date'].min()} to {raw_df['Date'].max()}")

    # 2. คำนวณ Technical Indicators เฉพาะขอบเขตไฟล์ Train
    print(f" Executing Feature Engineering Pipeline (25 Technical Features)...")
    processed_df = build_feature_pipeline(raw_df, tick_size=tick_size)
    print(f"  -> Total Cleaned Train Rows for Training: {len(processed_df)}")

    # 3. เตรียมตัวแปรต้น X และตัวแปรตาม Y
    X_train = processed_df[FEATURE_COLUMNS]
    
    # 4. Fit Scaler เฉพาะ X_train ล้วนๆ
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)

    # 5. โหลดอินสแตนซ์ของ 3 อัลกอริทึม
    all_models = get_model_instances()

    results = {}
    fitted_models = {}

    # ----------------------------------------------------
    # Task 1: Y_Price (Regression)
    # ----------------------------------------------------
    print("\n--- Training Task 1: Y_Price (Regression) ---")
    y_p = processed_df['Y_Price']
    
    # ANN
    ann_p = all_models['Y_Price']['ANN']
    ann_p.fit(X_train_scaled, y_p)
    rmse_ann = np.sqrt(mean_squared_error(y_p, ann_p.predict(X_train_scaled)))
    
    # XGBoost / HistGB
    xgb_p = all_models['Y_Price']['XGBoost']
    xgb_p.fit(X_train, y_p)
    rmse_xgb = np.sqrt(mean_squared_error(y_p, xgb_p.predict(X_train)))
    
    # Random Forest
    rf_p = all_models['Y_Price']['RandomForest']
    rf_p.fit(X_train, y_p)
    rmse_rf = np.sqrt(mean_squared_error(y_p, rf_p.predict(X_train)))
    
    results['Y_Price (RMSE ↓)'] = {'ANN': round(rmse_ann, 4), 'XGBoost': round(rmse_xgb, 4), 'RandomForest': round(rmse_rf, 4)}
    
    # เลือกโมเดลที่ RMSE ต่ำสุด
    scores_p = results['Y_Price (RMSE ↓)']
    best_p_algo = min(scores_p, key=scores_p.get)
    fitted_models['Y_Price'] = (best_p_algo, ann_p if best_p_algo == 'ANN' else (xgb_p if best_p_algo == 'XGBoost' else rf_p))

    # ----------------------------------------------------
    # Task 2: Y_Direction (Classification Up/Down)
    # ----------------------------------------------------
    print("--- Training Task 2: Y_Direction (Classification) ---")
    y_d = processed_df['Y_Direction']
    
    # ANN
    ann_d = all_models['Y_Direction']['ANN']
    ann_d.fit(X_train_scaled, y_d)
    pred_ann_d = np.round(ann_d.predict(X_train_scaled)).astype(int)
    acc_ann_d = accuracy_score(y_d, pred_ann_d) * 100
    
    # XGBoost / HistGB
    xgb_d = all_models['Y_Direction']['XGBoost']
    xgb_d.fit(X_train, y_d)
    acc_xgb_d = accuracy_score(y_d, xgb_d.predict(X_train)) * 100
    
    # Random Forest
    rf_d = all_models['Y_Direction']['RandomForest']
    rf_d.fit(X_train, y_d)
    acc_rf_d = accuracy_score(y_d, rf_d.predict(X_train)) * 100
    
    results['Y_Direction (Accuracy % ↑)'] = {'ANN': round(acc_ann_d, 2), 'XGBoost': round(acc_xgb_d, 2), 'RandomForest': round(acc_rf_d, 2)}
    
    scores_d = results['Y_Direction (Accuracy % ↑)']
    best_d_algo = max(scores_d, key=scores_d.get)
    fitted_models['Y_Direction'] = (best_d_algo, ann_d if best_d_algo == 'ANN' else (xgb_d if best_d_algo == 'XGBoost' else rf_d))

    # ----------------------------------------------------
    # Task 3: Y_EvenOdd (Classification Even/Odd)
    # ----------------------------------------------------
    print("--- Training Task 3: Y_EvenOdd (Classification) ---")
    y_eo = processed_df['Y_EvenOdd']
    
    # ANN
    ann_eo = all_models['Y_EvenOdd']['ANN']
    ann_eo.fit(X_train_scaled, y_eo)
    pred_ann_eo = np.round(ann_eo.predict(X_train_scaled)).astype(int)
    acc_ann_eo = accuracy_score(y_eo, pred_ann_eo) * 100
    
    # XGBoost / HistGB
    xgb_eo = all_models['Y_EvenOdd']['XGBoost']
    xgb_eo.fit(X_train, y_eo)
    acc_xgb_eo = accuracy_score(y_eo, xgb_eo.predict(X_train)) * 100
    
    # Random Forest
    rf_eo = all_models['Y_EvenOdd']['RandomForest']
    rf_eo.fit(X_train, y_eo)
    acc_rf_eo = accuracy_score(y_eo, rf_eo.predict(X_train)) * 100
    
    results['Y_EvenOdd (Accuracy % ↑)'] = {'ANN': round(acc_ann_eo, 2), 'XGBoost': round(acc_xgb_eo, 2), 'RandomForest': round(acc_rf_eo, 2)}
    
    scores_eo = results['Y_EvenOdd (Accuracy % ↑)']
    best_eo_algo = max(scores_eo, key=scores_eo.get)
    fitted_models['Y_EvenOdd'] = (best_eo_algo, ann_eo if best_eo_algo == 'ANN' else (xgb_eo if best_eo_algo == 'XGBoost' else rf_eo))

    # 6. สรุปผลตาราง 3x3 Matrix บน Training Set
    matrix_df = pd.DataFrame(results).T
    print("\n-------------------------------------------------------")
    print(f"📊 PURE TRAIN 3x3 EXPERIMENT MATRIX [{ticker}]")
    print("-------------------------------------------------------")
    print(matrix_df.to_string())
    print("\n🏆 WINNER MODELS ON TRAIN SET:")
    print(f"  - Y_Price     : {best_p_algo} (RMSE: {scores_p[best_p_algo]})")
    print(f"  - Y_Direction : {best_d_algo} (Accuracy: {scores_d[best_d_algo]}%)")
    print(f"  - Y_EvenOdd   : {best_eo_algo} (Accuracy: {scores_eo[best_eo_algo]}%)")

    # 7. เซฟ Artifacts
    os.makedirs("models", exist_ok=True)
    save_path = os.path.join("models", f"{ticker}_pure_train_artifacts.pkl")
    artifacts = {
        'scaler': scaler,
        'feature_columns': FEATURE_COLUMNS,
        'model_price': fitted_models['Y_Price'],
        'model_direction': fitted_models['Y_Direction'],
        'model_even_odd': fitted_models['Y_EvenOdd']
    }
    joblib.dump(artifacts, save_path)
    print(f" Saved pure train artifacts to: {save_path}\n")

    return matrix_df


def main():
    print("=========================================================")
    print("🚀 CN340 PURE TRAIN-ONLY EXPERIMENT (2023 - 2025)")
    print("=========================================================")

    configs = {
        'ADVANC': {
            'train_csv': 'data/ADVANC_train_2021_2024.csv',
            'tick_size': 1.00
        },
        'KBANK': {
            'train_csv': 'data/KBANK_train_2021_2024.csv',
            'tick_size': 0.50
        }
    }

    for ticker, cfg in configs.items():
        train_pure_stock_model(
            ticker=ticker,
            train_csv_path=cfg['train_csv'],
            tick_size=cfg['tick_size']
        )

    print("\n=========================================================")
    print("🎉 PURE TRAIN-ONLY EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("=========================================================")


if __name__ == "__main__":
    main()
