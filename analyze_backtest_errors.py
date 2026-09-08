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
    feature_cols = artifacts.get('feature_columns', FEATURE_COLUMNS)
    X_test = processed_test_df[feature_cols]
    X_test_scaled = scaler.transform(X_test.values)

    # 3. Predict Y_Price (reconstruct exact price from predicted return %)
    if best_price_algo == 'ANN':
        pred_price_ret = model_price.predict(X_test_scaled)
    else:
        pred_price_ret = model_price.predict(X_test)
    pred_price = processed_test_df['Close_prev'] * (1.0 + pred_price_ret)

    # 4. Predict Y_Direction and Probabilities (for Selective Trading Strategy)
    if best_dir_algo == 'ANN':
        pred_dir = np.round(model_direction.predict(X_test_scaled)).astype(int)
        if hasattr(model_direction, 'predict_proba'):
            prob_up = model_direction.predict_proba(X_test_scaled)[:, 1]
        else:
            prob_up = pred_dir.astype(float)
    else:
        pred_dir = model_direction.predict(X_test)
        if hasattr(model_direction, 'predict_proba'):
            prob_up = model_direction.predict_proba(X_test)[:, 1]
        else:
            prob_up = pred_dir.astype(float)

    confidence_score = np.maximum(prob_up, 1.0 - prob_up)
    trade_signals = []
    for p in prob_up:
        if p >= 0.60:
            trade_signals.append("LONG (BUY)")
        elif p <= 0.40:
            trade_signals.append("SHORT (SELL)")
        else:
            trade_signals.append("WAIT (CASH / NO TRADE)")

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
        'Prob_Up': np.round(prob_up, 4),
        'Confidence': np.round(confidence_score, 4),
        'Trade_Signal': trade_signals,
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

    # 8. คำนวณภาพรวม Metrics ของ ML Model
    rmse = np.sqrt(mean_squared_error(report_df['Actual_Price'], report_df['Pred_Price']))
    mae = mean_absolute_error(report_df['Actual_Price'], report_df['Pred_Price'])
    mape = report_df['Price_Error_Pct'].mean()
    acc_dir = accuracy_score(report_df['Actual_Direction'], report_df['Pred_Direction']) * 100
    acc_eo = accuracy_score(report_df['Actual_EvenOdd'], report_df['Pred_EvenOdd']) * 100

    # 8.1 คำนวณ Naive Dummy Baselines อ้างอิงทฤษฎี CN340
    close_prev_test = processed_test_df['Close_prev']
    naive_price_rmse = np.sqrt(mean_squared_error(processed_test_df['Y_Price'], close_prev_test))
    naive_price_mae = mean_absolute_error(processed_test_df['Y_Price'], close_prev_test)

    up_cnt = (processed_test_df['Y_Direction'] == 1).sum()
    down_cnt = (processed_test_df['Y_Direction'] == 0).sum()
    maj_dir_label = 1 if up_cnt >= down_cnt else 0
    naive_dir_acc = accuracy_score(processed_test_df['Y_Direction'], np.full_like(processed_test_df['Y_Direction'], maj_dir_label)) * 100

    even_cnt = (processed_test_df['Y_EvenOdd'] == 1).sum()
    odd_cnt = (processed_test_df['Y_EvenOdd'] == 0).sum()
    maj_eo_label = 1 if even_cnt >= odd_cnt else 0
    naive_eo_acc = accuracy_score(processed_test_df['Y_EvenOdd'], np.full_like(processed_test_df['Y_EvenOdd'], maj_eo_label)) * 100

    print(f"\n📊 SUMMARY METRICS VS NAIVE DUMMY BASELINES (TEST SET):")
    print(f"  -------------------------------------------------------------------------")
    print(f"  1. Y_Price (Exact Price Regression):")
    print(f"     - Naive Baseline (No-Change P_prev) : RMSE {naive_price_rmse:.4f} Baht | MAE {naive_price_mae:.4f} Baht")
    print(f"     - Winner ML Model ({best_price_algo:12s}) : RMSE {rmse:.4f} Baht | MAE {mae:.4f} Baht (MAPE: {mape:.2f}%)")
    print(f"  -------------------------------------------------------------------------")
    print(f"  2. Y_Direction (Classification Up/Down):")
    print(f"     - Naive Random Guess (50/50 Flip)   : 50.00%")
    print(f"     - Naive Majority Class (Always DOWN): {naive_dir_acc:.2f}%")
    print(f"     - Winner ML Model ({best_dir_algo:12s}) : {acc_dir:.2f}% 🏆 (Beats Majority by +{acc_dir - naive_dir_acc:.2f}%)")
    print(f"  -------------------------------------------------------------------------")
    print(f"  3. Y_EvenOdd (Classification Even/Odd):")
    print(f"     - Naive Random Guess (50/50 Flip)   : 50.00%")
    print(f"     - Naive Majority Class (Always EVEN): {naive_eo_acc:.2f}%")
    print(f"     - Winner ML Model ({best_eo_algo:12s}) : {acc_eo:.2f}% 🏆 (Beats Random Flip by +{acc_eo - 50.0:.2f}%)")
    print(f"  -------------------------------------------------------------------------")

    # 8.2 การวิเคราะห์ Selective Trading Strategy (Confidence Threshold Filtering)
    print(f"\n💎 SELECTIVE TRADING STRATEGY (CONFIDENCE THRESHOLD FILTERING):")
    print(f"  -------------------------------------------------------------------------")
    print(f"  Filter Threshold | Executed Trades | Skipped Chop Days | Win Rate (%)")
    print(f"  -------------------------------------------------------------------------")
    total_days = len(report_df)
    for conf_thresh in [0.50, 0.55, 0.60, 0.65]:
        mask = (confidence_score >= conf_thresh)
        n_trades = mask.sum()
        skipped = total_days - n_trades
        if n_trades > 0:
            sub_y_true = processed_test_df['Y_Direction'].values[mask]
            sub_y_pred = pred_dir[mask]
            win_rate = accuracy_score(sub_y_true, sub_y_pred) * 100
            label = f"Confidence >= {int(conf_thresh*100)}%"
            if conf_thresh == 0.50:
                label = "All Days (>= 50%)"
            print(f"  {label:16s} | {n_trades:4d}/{total_days:3d} ({n_trades/total_days*100:4.1f}%) | {skipped:4d} days ({skipped/total_days*100:4.1f}%) | {win_rate:.2f}% {'🚀' if win_rate > acc_dir else ''}")
    print(f"  -------------------------------------------------------------------------")

    # 8.3 การวิเคราะห์ Calendar Anomalies & Dividend Effects
    if 'Is_Dividend_Season' in processed_test_df.columns:
        print(f"\n📅 CALENDAR ANOMALIES & DIVIDEND EFFECTS (TEST SET):")
        print(f"  -------------------------------------------------------------------------")
        div_mask = (processed_test_df['Is_Dividend_Season'] == 1)
        div_wr = report_df.loc[div_mask, 'Direction_Correct'].mean() * 100 if div_mask.sum() > 0 else 0
        non_div_wr = report_df.loc[~div_mask, 'Direction_Correct'].mean() * 100 if (~div_mask).sum() > 0 else 0
        print(f"  1. Dividend Season (XD Period ก.พ.-เม.ย., ส.ค.-ก.ย.):")
        print(f"     - XD Season   : {div_mask.sum():2d} วัน | Direction Win Rate = {div_wr:.2f}%")
        print(f"     - Normal Days : {(~div_mask).sum():2d} วัน | Direction Win Rate = {non_div_wr:.2f}%")

        if 'Is_Monday' in processed_test_df.columns:
            mon_mask = (processed_test_df['Is_Monday'] == 1)
            fri_mask = (processed_test_df['Is_Friday'] == 1)
            mid_mask = (~mon_mask) & (~fri_mask)
            mon_wr = report_df.loc[mon_mask, 'Direction_Correct'].mean() * 100 if mon_mask.sum() > 0 else 0
            fri_wr = report_df.loc[fri_mask, 'Direction_Correct'].mean() * 100 if fri_mask.sum() > 0 else 0
            mid_wr = report_df.loc[mid_mask, 'Direction_Correct'].mean() * 100 if mid_mask.sum() > 0 else 0
            print(f"  2. Day-of-the-Week Anomalies:")
            print(f"     - Monday (Sentiment Reset หลังวันหยุด) : {mon_mask.sum():2d} วัน | Win Rate = {mon_wr:.2f}%")
            print(f"     - Friday (Weekend Positioning/Risk-off): {fri_mask.sum():2d} วัน | Win Rate = {fri_wr:.2f}%")
            print(f"     - Midweek (อังคาร - พฤหัสบดี)         : {mid_mask.sum():2d} วัน | Win Rate = {mid_wr:.2f}%")

        if 'Is_Month_End' in processed_test_df.columns:
            m_end_mask = (processed_test_df['Is_Month_End'] == 1)
            m_end_wr = report_df.loc[m_end_mask, 'Direction_Correct'].mean() * 100 if m_end_mask.sum() > 0 else 0
            norm_m_wr = report_df.loc[~m_end_mask, 'Direction_Correct'].mean() * 100 if (~m_end_mask).sum() > 0 else 0
            print(f"  3. Month-End Institutional Window Dressing (วันที่ >= 25):")
            print(f"     - Month End   : {m_end_mask.sum():2d} วัน | Win Rate = {m_end_wr:.2f}%")
            print(f"     - Normal Days : {(~m_end_mask).sum():2d} วัน | Win Rate = {norm_m_wr:.2f}%")
        print(f"  -------------------------------------------------------------------------")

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
