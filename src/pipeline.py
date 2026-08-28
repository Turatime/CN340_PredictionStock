"""
src/pipeline.py
-------------------------------------------------------------------------
โมดูลควบคุม Pipeline การรันการทดลอง 3x3 Experiment Matrix:
- แบ่งข้อมูลตามอนุกรมเวลา (Time Series Split) ตามเกณฑ์ CN340:
  * Train Set: 2023 - 2025
  * Validation Set: มกราคม - มิถุนายน 2026
  * Test Set: กรกฎาคม - สิงหาคม 2026
- เทรนและเปรียบเทียบ 3 อัลกอริทึม (ANN, XGBoost, Random Forest) ข้าม 3 โจทย์
- สรุปผลเป็นตาราง 3x3 Matrix
- เซฟโมเดลผู้ชนะ (Best Models) และ Scaler เก็บไว้ใช้งานวันพรีเซนต์
-------------------------------------------------------------------------
"""

import os
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, f1_score

from src.features import FEATURE_COLUMNS
from src.models import get_model_instances, prepare_scaled_features


def time_series_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    แบ่งข้อมูลตามอนุกรมเวลา (70.5% / 14.7% / 14.9% Strategy B):
    - Train: 2021-01-01 - 2024-12-31 (48 เดือน / ~70%)
    - Validation: 2025-01-01 - 2025-10-31 (10 เดือน / ~15%)
    - Test: 2025-11-01 - 2026-08-31 (10 เดือน / ~15%)
    """
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])

    train_df = df[(df['Date'] >= '2021-01-01') & (df['Date'] <= '2024-12-31')].reset_index(drop=True)
    val_df   = df[(df['Date'] >= '2025-01-01') & (df['Date'] <= '2025-10-31')].reset_index(drop=True)
    test_df  = df[(df['Date'] >= '2025-11-01') & (df['Date'] <= '2026-08-31')].reset_index(drop=True)

    return train_df, val_df, test_df


def evaluate_task_models(
    models_dict: Dict[str, Any],
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame, y_val: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    task_type: str,
    task_name: str
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    เทรนและประเมินผล 3 อัลกอริทึมสำหรับ 1 โจทย์ (Task)
    """
    scores = {}
    fitted_models = {}

    for algo_name, model in models_dict.items():
        # เลือกใช้ข้อมูล Scaled เฉพาะโมเดล ANN
        if algo_name == 'ANN':
            X_tr, X_v, X_ts = X_train_scaled, X_val_scaled, X_test_scaled
        else:
            X_tr, X_v, X_ts = X_train, X_val, X_test

        # Train Model
        model.fit(X_tr, y_train)
        fitted_models[algo_name] = model

        # Predict on Test Set
        preds = model.predict(X_ts)

        if task_type == 'regression':
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            scores[algo_name] = round(rmse, 4)
        else:
            # Classification
            if algo_name == 'ANN' and task_type == 'classification':
                preds = np.round(preds).astype(int)
            acc = accuracy_score(y_test, preds) * 100
            scores[algo_name] = round(acc, 2)

    return scores, fitted_models


def run_3x3_experiment_pipeline(df_processed: pd.DataFrame, ticker_symbol: str = "STOCK", save_dir: str = "models") -> pd.DataFrame:
    """
    รันกระบวนการรันการทดลอง 3x3 Matrix ทั้งหมดและบันทึกโมเดลผู้ชนะ
    """
    print(f"\n=======================================================")
    print(f"🚀 STARTING 3x3 EXPERIMENT PIPELINE FOR: {ticker_symbol}")
    print(f"=======================================================")

    # 1. Split Data
    train_df, val_df, test_df = time_series_split(df_processed)
    print(f" Data Split Completed:")
    print(f"  - Train Set (2023-2025) : {len(train_df)} rows")
    print(f"  - Val Set   (2026 H1)   : {len(val_df)} rows")
    print(f"  - Test Set  (2026 Jul-Aug): {len(test_df)} rows")

    X_train, X_val, X_test = train_df[FEATURE_COLUMNS], val_df[FEATURE_COLUMNS], test_df[FEATURE_COLUMNS]

    # 2. Prepare Scaled Features (for ANN)
    X_tr_scaled, X_v_scaled, X_ts_scaled, scaler = prepare_scaled_features(X_train.values, X_val.values, X_test.values)

    # 3. Load Models Configuration
    all_models = get_model_instances()

    matrix_results = {}
    best_models_dict = {}

    # ----------------------------------------------------
    # Task 1: Y_Price (Regression)
    # ----------------------------------------------------
    scores_price, fitted_price = evaluate_task_models(
        all_models['Y_Price'],
        X_train, train_df['Y_Price'],
        X_val, val_df['Y_Price'],
        X_test, test_df['Y_Price'],
        X_tr_scaled, X_v_scaled, X_ts_scaled,
        task_type='regression', task_name='Y_Price'
    )
    matrix_results['Y_Price (RMSE ↓)'] = scores_price
    # เลือกโมเดลที่ RMSE ต่ำสุด
    best_algo_price = min(scores_price, key=scores_price.get)
    best_models_dict['Y_Price'] = fitted_price[best_algo_price]

    # ----------------------------------------------------
    # Task 2: Y_Direction (Classification Up/Down)
    # ----------------------------------------------------
    scores_dir, fitted_dir = evaluate_task_models(
        all_models['Y_Direction'],
        X_train, train_df['Y_Direction'],
        X_val, val_df['Y_Direction'],
        X_test, test_df['Y_Direction'],
        X_tr_scaled, X_v_scaled, X_ts_scaled,
        task_type='classification', task_name='Y_Direction'
    )
    matrix_results['Y_Direction (Accuracy % ↑)'] = scores_dir
    # เลือกโมเดลที่ Accuracy สูงสุด
    best_algo_dir = max(scores_dir, key=scores_dir.get)
    best_models_dict['Y_Direction'] = fitted_dir[best_algo_dir]

    # ----------------------------------------------------
    # Task 3: Y_EvenOdd (Classification Even/Odd)
    # ----------------------------------------------------
    scores_eo, fitted_eo = evaluate_task_models(
        all_models['Y_EvenOdd'],
        X_train, train_df['Y_EvenOdd'],
        X_val, val_df['Y_EvenOdd'],
        X_test, test_df['Y_EvenOdd'],
        X_tr_scaled, X_v_scaled, X_ts_scaled,
        task_type='classification', task_name='Y_EvenOdd'
    )
    matrix_results['Y_EvenOdd (Accuracy % ↑)'] = scores_eo
    # เลือกโมเดลที่ Accuracy สูงสุด
    best_algo_eo = max(scores_eo, key=scores_eo.get)
    best_models_dict['Y_EvenOdd'] = fitted_eo[best_algo_eo]

    # 4. Summary Matrix Table
    matrix_df = pd.DataFrame(matrix_results).T
    print("\n-------------------------------------------------------")
    print(f"📊 3x3 EXPERIMENT MATRIX SUMMARY TABLE [{ticker_symbol}]")
    print("-------------------------------------------------------")
    print(matrix_df.to_string())
    print("\n🏆 WINNER MODELS FOR DEPLOYMENT:")
    print(f"  - Y_Price     : {best_algo_price} (RMSE: {scores_price[best_algo_price]})")
    print(f"  - Y_Direction : {best_algo_dir} (Accuracy: {scores_dir[best_algo_dir]}%)")
    print(f"  - Y_EvenOdd   : {best_algo_eo} (Accuracy: {scores_eo[best_algo_eo]}%)")

    # 5. Save Artifacts (Best Models & Scaler)
    os.makedirs(save_dir, exist_ok=True)
    artifacts = {
        'scaler': scaler,
        'feature_columns': FEATURE_COLUMNS,
        'best_model_price': (best_algo_price, best_models_dict['Y_Price']),
        'best_model_dir': (best_algo_dir, best_models_dict['Y_Direction']),
        'best_model_eo': (best_algo_eo, best_models_dict['Y_EvenOdd'])
    }
    save_path = os.path.join(save_dir, f"{ticker_symbol}_pipeline_artifacts.pkl")
    joblib.dump(artifacts, save_path)
    print(f" Saved pipeline artifacts to: {save_path}\n")

    return matrix_df
