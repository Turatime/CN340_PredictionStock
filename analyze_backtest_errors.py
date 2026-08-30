"""
analyze_backtest_errors.py
-------------------------------------------------------------------------
สคริปต์สำหรับ Backtesting และเจาะลึก Error Analysis (Diagnostic Inspection):
1. โหลดโมเดล artifacts ในโฟลเดอร์ models/
2. รัน Backtest บนชุดข้อมูล Test Set (2025 Nov - 2026 Aug)
3. วิเคราะห์สาเหตุของความผิดพลาด (Error Reason) แยกเป็นรายวัน
4. บันทึกไฟล์ CSV สรุปผลละเอียดเก็บไว้ที่โฟลเดอร์ backtest/
-------------------------------------------------------------------------
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, confusion_matrix

from src.features import build_feature_pipeline, FEATURE_COLUMNS


def determine_error_reason(row):
    """
    วิเคราะห์สาเหตุการทายผิดพลาดในแต่ละวันทาง Financial ML
    """
    reasons = []

    # 1. วิเคราะห์ฝั่งราคา (Y_Price)
    abs_err = row['Abs_Price_Error']
    if abs_err >= 5.0:
        reasons.append("ราคาปิดผันผวนต่างจาก 16:00 น. มาก (ATC Closing Price Volatility)")
    elif abs_err >= 2.0:
        reasons.append("ราคาผันผวนปานกลางช่วงปิดตลาด")

    # 2. วิเคราะห์ฝั่งทิศทาง (Y_Direction)
    if row['Direction_Correct'] == 0:
        if abs(row['Intraday_Return_%']) < 0.3:
            reasons.append("ราคาวิ่งแคบเกือบเท่าเดิม (Sideways Noise)")
        else:
            reasons.append("เกิดการกลับตัวกะทันหันช่วงปิดตลาด 16:00-16:30 น. (Reversal Gap)")

    # 3. วิเคราะห์ฝั่งเลขคู่คี่ (Y_EvenOdd)
    if row['EvenOdd_Correct'] == 0:
        reasons.append("สัญญาณ Microstructure Noise ในช่วงประมูลราคาปิด ATC (Near Random Walk 50/50)")

    if not reasons:
        return "ทำนายได้แม่นยำ (Normal Prediction)"
    else:
        return " | ".join(reasons)


def analyze_errors_for_ticker(ticker: str, test_csv_path: str, artifact_path: str, tick_size: float, output_dir: str = "backtest"):
    print(f"\n=========================================================")
    print(f"🔍 BACKTEST & DIAGNOSTIC ERROR ANALYSIS FOR: {ticker}")
    print(f"=========================================================")

    if not os.path.exists(artifact_path):
        print(f"❌ Artifact path not found: {artifact_path}")
        return

    # 1. โหลด Artifacts (Scaler และ Models)
    artifacts = joblib.load(artifact_path)
    scaler = artifacts['scaler']

    if 'model_price' in artifacts:
        best_price_algo, model_price = artifacts['model_price']
        best_dir_algo, model_direction = artifacts['model_direction']
        best_eo_algo, model_even_odd = artifacts['model_even_odd']
    else:
        best_price_algo, model_price = artifacts['best_model_price']
        best_dir_algo, model_direction = artifacts['best_model_dir']
        best_eo_algo, model_even_odd = artifacts['best_model_eo']

    print(f" 🤖 Selected Winner Models:")
    print(f"    - Price Regression : {best_price_algo}")
    print(f"    - Direction Cls    : {best_dir_algo}")
    print(f"    - Even/Odd Cls     : {best_eo_algo}")

    # 2. โหลดข้อมูลและรัน Feature Engineering
    raw_test_df = pd.read_csv(test_csv_path)
    processed_test_df = build_feature_pipeline(raw_test_df, tick_size=tick_size)

    X_test = processed_test_df[FEATURE_COLUMNS]
    X_test_scaled = scaler.transform(X_test.values)

    # 3. Predict Y_Price (reconstruct exact price from predicted return %)
    if best_price_algo == 'ANN':
        pred_price_ret = model_price.predict(X_test_scaled)
    else:
        pred_price_ret = model_price.predict(X_test)
    pred_price = processed_test_df['Close_prev'] * (1.0 + pred_price_ret)

    # 4. Predict Y_Direction
    if best_dir_algo == 'ANN':
        pred_dir = np.round(model_direction.predict(X_test_scaled)).astype(int)
    else:
        pred_dir = model_direction.predict(X_test)

    # 5. Predict Y_EvenOdd
    if best_eo_algo == 'ANN':
        pred_eo = np.round(model_even_odd.predict(X_test_scaled)).astype(int)
    else:
        pred_eo = model_even_odd.predict(X_test)

    # 6. สร้าง DataFrame สรุปผลรายวัน
    report_df = pd.DataFrame({
        'Date': processed_test_df['Date'],
        'Actual_Price': np.round(processed_test_df['Y_Price'], 2),
        'Pred_Price': np.round(pred_price, 2),
        'Abs_Price_Error': np.round(np.abs(processed_test_df['Y_Price'] - pred_price), 2),
        'Price_Error_Pct': np.round(np.abs(processed_test_df['Y_Price'] - pred_price) / processed_test_df['Y_Price'] * 100, 2),
        
        'Actual_Direction': processed_test_df['Y_Direction'],
        'Pred_Direction': pred_dir,
        'Direction_Correct': (processed_test_df['Y_Direction'] == pred_dir).astype(int),
        
        'Actual_EvenOdd': processed_test_df['Y_EvenOdd'],
        'Pred_EvenOdd': pred_eo,
        'EvenOdd_Correct': (processed_test_df['Y_EvenOdd'] == pred_eo).astype(int),

        'Intraday_Return_%': np.round(processed_test_df['Intraday_Return'], 2),
        'Volat_5D_%': np.round(processed_test_df['Volat_5D'], 2),
        'RSI_14': np.round(processed_test_df['RSI_14'], 2)
    })

    # 7. เพิ่มคอลัมน์วิเคราะห์สาเหตุความผิดพลาด (Error Reason) รายวัน
    report_df['Error_Reason'] = report_df.apply(determine_error_reason, axis=1)

    # 8. คำนวณภาพรวม Metrics
    rmse = np.sqrt(mean_squared_error(report_df['Actual_Price'], report_df['Pred_Price']))
    mae = mean_absolute_error(report_df['Actual_Price'], report_df['Pred_Price'])
    mape = report_df['Price_Error_Pct'].mean()
    acc_dir = accuracy_score(report_df['Actual_Direction'], report_df['Pred_Direction']) * 100
    acc_eo = accuracy_score(report_df['Actual_EvenOdd'], report_df['Pred_EvenOdd']) * 100

    print(f"\n📊 SUMMARY METRICS ON TEST SET:")
    print(f"  - Price RMSE               : {rmse:.4f} Baht")
    print(f"  - Price MAE                : {mae:.4f} Baht")
    print(f"  - Price MAPE (Avg % Error) : {mape:.2f}%")
    print(f"  - Direction Accuracy       : {acc_dir:.2f}%")
    print(f"  - Even/Odd Accuracy        : {acc_eo:.2f}%")

    # 9. ส่งออกไฟล์รายงานสรุปรายวันไปยังโฟลเดอร์ backtest/
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"error_analysis_{ticker}.csv")
    report_df.to_csv(output_path, index=False)
    print(f"\n💾 Saved daily backtest error report to: {output_path}")


def main():
    tickers = {
        'ADVANC': {
            'test_csv': 'data/ADVANC_test_2025_Nov_2026_Aug.csv',
            'artifact': 'models/ADVANC_combined_train_val_artifacts.pkl',
            'tick_size': 1.00
        },
        'KBANK': {
            'test_csv': 'data/KBANK_test_2025_Nov_2026_Aug.csv',
            'artifact': 'models/KBANK_combined_train_val_artifacts.pkl',
            'tick_size': 0.50
        }
    }

    for ticker, cfg in tickers.items():
        analyze_errors_for_ticker(
            ticker=ticker,
            test_csv_path=cfg['test_csv'],
            artifact_path=cfg['artifact'],
            tick_size=cfg['tick_size'],
            output_dir='backtest'
        )


if __name__ == "__main__":
    main()
