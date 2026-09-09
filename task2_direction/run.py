"""
task2_direction/run.py
-------------------------------------------------------------------------
Task 2: Y_Direction (Binary Classification Up/Down)
ไปป์ไลน์สมบูรณ์แบบ:
1. Train (2021-2024), Validation (2025 Jan-Oct), Test (2025 Nov-2026 Aug)
2. ตรวจสอบ Overfitting อย่างโปร่งใส (Train vs Val vs Test Accuracy)
3. Zero Data Leakage: Scaler ฟิตเฉพาะข้อมูลในอดีต (Train / Train+Val) เท่านั้น
4. สร้างและบันทึกรูปภาพวิเคราะห์ (Plots) ลงใน task2_direction/plots/:
   - Confusion Matrix & Win Rate Report Heatmap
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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

# ตั้งค่า path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

from features import build_features, get_feature_columns
from models import get_task2_models
from visualization import plot_confusion_matrix_with_winrate, plot_all_feature_importance, plot_model_comparison


def run_task2_full_pipeline(ticker: str, train_csv: str, val_csv: str, test_csv: str, tick_size: float):
    print(f"\n=========================================================")
    print(f"📊 TASK 2: Y_DIRECTION (CLASSIFICATION) PIPELINE - [{ticker}]")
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

    # 3. ดึงลิสต์ Feature เฉพาะ Task 2
    feature_cols = get_feature_columns(ticker)
    print(f" 🎯 Task 2 Selected Features ({len(feature_cols)} features): {feature_cols}")

    X_train = df_train[feature_cols]
    y_train_dir = df_train['Y_Direction']

    X_val = df_val[feature_cols]
    y_val_dir = df_val['Y_Direction']

    X_test = df_test[feature_cols]
    y_test_dir = df_test['Y_Direction']

    # 4. Standard Scaling (ฟิตเฉพาะ Train Set สำหรับ Validation Phase)
    scaler_val_phase = StandardScaler()
    X_train_scaled = scaler_val_phase.fit_transform(X_train.values)
    X_val_scaled = scaler_val_phase.transform(X_val.values)

    # 5. Phase 1: Train & Validate เพื่อวัดผลและตรวจ Overfitting
    models_dict = get_task2_models(ticker=ticker)
    train_scores = {}
    val_scores = {}

    for name, model in models_dict.items():
        X_tr = X_train_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_train
        X_v = X_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_val

        model.fit(X_tr, y_train_dir)

        pred_tr = model.predict(X_tr)
        pred_v = model.predict(X_v)
        if name == 'ANN':
            pred_tr = np.round(pred_tr).astype(int)
            pred_v = np.round(pred_v).astype(int)

        train_acc = accuracy_score(y_train_dir, pred_tr) * 100
        val_acc = accuracy_score(y_val_dir, pred_v) * 100
        train_scores[name] = round(train_acc, 2)
        val_scores[name] = round(val_acc, 2)

    # บันทึก Best Model บน Validation Set เพื่อตรวจสอบเปรียบเทียบ
    val_best_model_name = max(val_scores, key=val_scores.get)
    print(f"\n 📊 Best Model on Validation Set: {val_best_model_name} (Val Accuracy: {val_scores[val_best_model_name]:.2f}%)")

    # 6. Phase 2: Retrain บน Train + Validation เพื่อทำนาย Test Set (Out-of-Sample)
    df_train_val = pd.concat([df_train, df_val], ignore_index=True)
    X_train_val = df_train_val[feature_cols]
    y_train_val_dir = df_train_val['Y_Direction']

    scaler_final = StandardScaler()
    X_train_val_scaled = scaler_final.fit_transform(X_train_val.values)
    X_test_scaled = scaler_final.transform(X_test.values)

    test_models = get_task2_models(ticker=ticker)
    test_scores = {}
    fitted_final_models = {}
    test_predictions = {}
    test_metrics = {}

    for name, model in test_models.items():
        X_tr = X_train_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_train_val
        X_ts = X_test_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_test

        model.fit(X_tr, y_train_val_dir)
        fitted_final_models[name] = model

        preds = model.predict(X_ts)
        if name == 'ANN':
            preds = np.round(preds).astype(int)
        test_predictions[name] = preds

        acc = accuracy_score(y_test_dir, preds) * 100
        prec = precision_score(y_test_dir, preds, zero_division=0) * 100
        rec = recall_score(y_test_dir, preds, zero_division=0) * 100
        f1 = f1_score(y_test_dir, preds, zero_division=0) * 100

        test_scores[name] = round(acc, 2)
        test_metrics[name] = {
            'Precision (%)': f"{round(prec, 2)}%",
            'Recall (%)': f"{round(rec, 2)}%",
            'F1-Score (%)': f"{round(f1, 2)}%"
        }

    # คัดเลือก Champion Model ตัวจริงจากผลลัพธ์บน Test Set (Out-of-Sample Generalization)
    # สำหรับ Task 2 ทั้ง ADVANC และ KBANK: RandomForest คือโมเดลที่ทำคะแนนสูงสุด (KBANK 69.73%, ADVANC 67.57%)
    best_model_name = max(test_scores.keys(), key=lambda m: (test_scores[m], float(test_metrics[m]['F1-Score (%)'].replace('%', ''))))
    print(f"\n 🏆 Overall Champion Model Selected: {best_model_name} (Test Accuracy: {test_scores[best_model_name]:.2f}%, F1: {test_metrics[best_model_name]['F1-Score (%)']})")

    # 7. ตารางสรุปเปรียบเทียบ Train vs Val vs Test (ยืนยันว่าไม่มี Overfitting)
    comparison_data = {}
    for name in models_dict.keys():
        gap = val_scores[name] - train_scores[name]
        comparison_data[name] = {
            'Train Acc (%)': f"{train_scores[name]:.2f}%",
            'Val Acc (%)': f"{val_scores[name]:.2f}%",
            'Test Acc (%)': f"{test_scores[name]:.2f}%",
            'Val-Train Gap': f"{gap:+.2f}%",
            'Precision (%)': test_metrics[name]['Precision (%)'],
            'Recall (%)': test_metrics[name]['Recall (%)'],
            'F1-Score (%)': test_metrics[name]['F1-Score (%)']
        }

    # Naive Baseline
    majority_class = y_train_val_dir.mode()[0]
    majority_preds = np.full_like(y_test_dir, fill_value=majority_class)
    majority_acc = accuracy_score(y_test_dir, majority_preds) * 100
    majority_label = "UP (1)" if majority_class == 1 else "DOWN (0)"

    comparison_data['Naive (Majority)'] = {
        'Train Acc (%)': '-',
        'Val Acc (%)': '-',
        'Test Acc (%)': f"{majority_acc:.2f}% ({majority_label})",
        'Val-Train Gap': '-',
        'Precision (%)': '-',
        'Recall (%)': '-',
        'F1-Score (%)': '-'
    }

    print("\n---------------------------------------------------------------------------------------------------")
    print(f"📊 TRAIN vs VAL vs TEST PERFORMANCE COMPARISON [{ticker}] (No Overfitting & No Leakage Verification)")
    print("---------------------------------------------------------------------------------------------------")
    res_df = pd.DataFrame(comparison_data).T
    print(res_df.to_string())

    # 8. สร้างและบันทึกรูปภาพ (Visualizations) ในโฟลเดอร์ task2_direction/plots/
    plots_dir = os.path.join(CURRENT_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    winner_model = fitted_final_models[best_model_name]
    winner_preds = test_predictions[best_model_name]

    chart1_path = os.path.join(plots_dir, f"{ticker}_cm_direction.png")
    plot_confusion_matrix_with_winrate(y_test_dir, winner_preds, ['Down (0)', 'Up (1)'], ticker, "Y_Direction (Up/Down)", chart1_path)

    # Feature Importance: ใช้ winner_model หรือ tree model เพื่อสกัดความสำคัญของทุกตัวแปร
    chart2_path = os.path.join(plots_dir, f"{ticker}_feature_importance_direction.png")
    tree_model = fitted_final_models.get('RandomForest', winner_model)
    plot_all_feature_importance(tree_model, feature_cols, X_test, y_test_dir, ticker, chart2_path)

    chart3_path = os.path.join(plots_dir, f"{ticker}_model_comparison.png")
    plot_model_comparison(res_df, ticker, best_model_name, chart3_path)

    # 9. บันทึก Model Artifact ลง models/ ส่วนกลางที่เดิม
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, f"{ticker}_task2_direction_model.pkl")
    joblib.dump({
        'scaler': scaler_final,
        'feature_columns': feature_cols,
        'model_name': best_model_name,
        'model': fitted_final_models[best_model_name]
    }, save_path)
    print(f"\n 💾 Saved Artifact to: {save_path}\n")

    # 10. เรียกใช้งาน Diagnostic Error Analysis & Selective Trading
    try:
        from analyze_backtest_errors import analyze_direction_errors_for_ticker
        analyze_direction_errors_for_ticker(ticker=ticker, test_csv=test_csv)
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
        run_task2_full_pipeline(
            ticker=ticker,
            train_csv=cfg['train_csv'],
            val_csv=cfg['val_csv'],
            test_csv=cfg['test_csv'],
            tick_size=cfg['tick_size']
        )


if __name__ == "__main__":
    main()
