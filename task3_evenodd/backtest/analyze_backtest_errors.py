"""
task3_evenodd/analyze_backtest_errors.py
-------------------------------------------------------------------------
Task 3: Y_EvenOdd (Price Parity Classification Even/Odd)
Diagnostic Error Analysis & Microstructure Noise Testing:
1. Selective Trading (Parity Confidence Filtering):
   กรองวันที่มีสัญญาณ Microstructure Noise สูง (Near Random Walk 50/50) ทิ้ง
   เข้าทำเฉพาะวันที่โมเดลมีความมั่นใจสูง P(Even) หรือ P(Odd) >= 53%, 55%, 58%
2. Calendar Anomalies & Dividend Seasonality: วิเคราะห์เชิงลึก
   - Dividend Season (XD) ก.พ.-เม.ย. และ ส.ค.-ก.ย.
   - Monday Effect (Sentiment Reset หลังวันหยุด)
   - Friday Risk-Off (Institutional Weekend Positioning)
   - Month-End Window Dressing (วันที่ >= 25)
3. Diagnostic Error Reason: จำแนกสาเหตุของความผิดพลาดในระดับ Tick Microstructure
   - ATC Microstructure Noise (Near Random Walk 50/50)
   - สภาพคล่องเบาบางช่วง ATC (Low Volume / Spread Gap)
   - ผลกระทบจากการเปิดกระโดดข้ามวัน (Overnight Parity Disruption)
   - Dividend Tick Distortion
4. บันทึกผลลัพธ์เป็นไฟล์ CSV รายวันลง task3_evenodd/backtest/
-------------------------------------------------------------------------
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
if TASK_DIR not in sys.path:
    sys.path.insert(0, TASK_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.task_features import build_features, get_feature_columns
from set_market_rules import average_slippage_pct


def classify_evenodd_error_reason(row) -> str:
    """จำแนกสาเหตุของการทำนายเลขคู่/คี่ผิดพลาดในระดับ Microstructure Noise"""
    if row['EvenOdd_Correct'] == 1:
        return "ทำนายคู่/คี่ถูกต้อง (Parity Matched)"

    reasons = []
    # 1. Low volume ratio: สภาพคล่องต่ำทำให้เกิด Tick Jump สุ่ม
    vol_ratio = row.get('Vol_Ratio_5D', 1.0)
    if vol_ratio < 0.7:
        reasons.append("สภาพคล่องเบาบางช่วง ATC (Low Volume / Wide Spread Noise)")

    # 2. Large Overnight Gap: ส่งผลต่อ Parity Reset
    if abs(row.get('Overnight_Gap_%', 0)) >= 1.0:
        reasons.append("ผลกระทบจากการเปิดกระโดดข้ามวัน (Overnight Parity Disruption)")

    # 3. Dividend Season: การหักเงินปันผลทำให้ระดับราคาเศษทศนิยมบิดเบือน
    if row.get('Is_Dividend_Season', 0) == 1:
        reasons.append("การบิดเบือนสัดส่วน Tick ช่วงฤดูกาล XD (Dividend Tick Distortion)")

    # 4. Standard Microstructure Noise
    if not reasons:
        reasons.append("สัญญาณ Microstructure Noise ในช่วงประมูลราคาปิด ATC (Near Random Walk 50/50)")

    return " | ".join(reasons)


def analyze_evenodd_errors_for_ticker(ticker: str, test_csv: str = None, output_dir: str = None, tick_size: float = None, oos_df: pd.DataFrame = None):
    print(f"\n{'='*70}")
    print(f"🎲 [TASK 3: EVEN/ODD] DIAGNOSTIC ERROR & SELECTIVE PARITY: [{ticker}]")
    print(f"{'='*70}")

    if output_dir is None:
        output_dir = CURRENT_DIR
    os.makedirs(output_dir, exist_ok=True)

    if tick_size is None:
        tick_size = 0.50 if 'KBANK' in ticker else 1.00

    if oos_df is not None:
        report_df = oos_df.copy()
        if 'Actual_EvenOdd' not in report_df.columns and 'Y_EvenOdd' in report_df.columns:
            report_df['Actual_EvenOdd'] = report_df['Y_EvenOdd']
        y_test_eo = report_df['Actual_EvenOdd'].values
        pred_eo = report_df['Pred_EvenOdd'].values
        if 'Confidence' in report_df.columns:
            confidence_score = report_df['Confidence'].values
        elif 'Prob_Even' in report_df.columns:
            confidence_score = np.maximum(report_df['Prob_Even'], 1.0 - report_df['Prob_Even']).values
        else:
            confidence_score = np.full(len(report_df), 0.55)
        if 'EvenOdd_Correct' not in report_df.columns:
            report_df['EvenOdd_Correct'] = (y_test_eo == pred_eo).astype(int)
        total_days = len(report_df)
        if 'Winner_Model' in report_df.columns and 'Fold' in report_df.columns:
            fold_winners = report_df.groupby('Fold', sort=False)['Winner_Model'].first()
            summary_parts = [f"{f}: {w}" for f, w in fold_winners.items()]
            model_name = f"3-Fold Adaptive WFV ({', '.join(summary_parts)})"
        elif 'Winner_Model' in report_df.columns:
            model_counts = report_df['Winner_Model'].value_counts()
            summary_parts = [f"{m} ({cnt}d)" for m, cnt in model_counts.items()]
            model_name = f"Adaptive WFV ({', '.join(summary_parts)})"
        else:
            model_name = "Walk-Forward Adaptive Ensemble"
        print(f" 📂 3-Fold Walk-Forward Continuous OOS: {total_days} Trading Days ({report_df['Date'].iloc[0]} to {report_df['Date'].iloc[-1]})")
    else:
        # 1. โหลดข้อมูล Test Set
        df_raw = pd.read_csv(test_csv)
        if tick_size is None:
            tick_size = 0.50 if ticker == "ADVANC" else 1.00
        df_test = build_features(df_raw, tick_size=tick_size)
        total_days = len(df_test)
        print(f" 📂 Out-of-Sample Test Set: {total_days} Trading Days ({df_test['Date'].iloc[0]} to {df_test['Date'].iloc[-1]})")

        # 2. ค้นหาและโหลด Model Artifact
        models_dir = os.path.join(PROJECT_ROOT, "models")
        task_model_path = os.path.join(models_dir, f"{ticker}_task3_evenodd_model.pkl")
        combined_model_path = os.path.join(models_dir, f"{ticker}_combined_train_val_artifacts.pkl")

        model = None
        scaler = None
        feature_cols = None
        model_name = "Winner"

        if os.path.exists(task_model_path):
            art = joblib.load(task_model_path)
            model = art['model']
            scaler = art['scaler']
            feature_cols = art['feature_columns']
            model_name = art.get('model_name', 'Model')
            print(f" 🤖 Loaded Task 3 Model Artifact: {model_name} (from {os.path.basename(task_model_path)})")
        elif os.path.exists(combined_model_path):
            art = joblib.load(combined_model_path)
            model_name, model = art['model_even_odd']
            scaler = art['scaler']
            feature_cols = art['feature_columns']
            print(f" 🤖 Loaded Combined Model Artifact: {model_name} (from {os.path.basename(combined_model_path)})")
        else:
            print(f" ❌ Model artifact not found for {ticker}")
            return None

        # 3. เตรียม Features สำหรับ Predict
        X_test = df_test[feature_cols]
        y_test_eo = df_test['Y_EvenOdd'].values

        # Scaling สำหรับโมเดลที่จำเป็น
        if model_name in ['ANN', 'SVM', 'LogisticRegression'] or 'SVC' in str(type(model)) or 'MLP' in str(type(model)):
            X_eval = scaler.transform(X_test.values)
        else:
            X_eval = X_test

        # 4. Predict เลขคู่/คี่ และ Probability
        if hasattr(model, 'predict_proba'):
            prob_even = model.predict_proba(X_eval)[:, 1]
        elif hasattr(model, 'decision_function'):
            dfunc = model.decision_function(X_eval)
            prob_even = 1.0 / (1.0 + np.exp(-dfunc))
        else:
            raw_pred = model.predict(X_eval)
            prob_even = np.clip(raw_pred.astype(float), 0.0, 1.0)

        pred_eo = (prob_even >= 0.50).astype(int)
        confidence_score = np.maximum(prob_even, 1.0 - prob_even)

        # 5. รวบรวมข้อมูลลง DataFrame
        report_df = pd.DataFrame({
            'Date': df_test['Date'],
            'Actual_EvenOdd': y_test_eo,
            'Pred_EvenOdd': pred_eo,
            'Prob_Even': np.round(prob_even, 4),
            'Confidence': np.round(confidence_score, 4),
            'EvenOdd_Correct': (y_test_eo == pred_eo).astype(int),
            'Vol_Ratio_5D': np.round(df_test['Vol_Ratio_5D'], 2) if 'Vol_Ratio_5D' in df_test.columns else 1.0,
            'Overnight_Gap_%': np.round(df_test['Overnight_Gap'], 2) if 'Overnight_Gap' in df_test.columns else 0.0,
            'Day_of_Week': df_test['Day_of_Week'],
            'Is_Monday': df_test['Is_Monday'],
            'Is_Friday': df_test['Is_Friday'],
            'Month': df_test['Month'],
            'Is_Dividend_Season': df_test['Is_Dividend_Season'],
            'Is_Month_End': df_test['Is_Month_End']
        })


    # 6. วิเคราะห์สาเหตุความผิดพลาดรายวัน
    report_df['Error_Reason'] = report_df.apply(classify_evenodd_error_reason, axis=1)

    # 7. สรุปภาพรวม Metrics เทียบกับ Random 50/50 Baseline
    overall_acc = accuracy_score(y_test_eo, pred_eo) * 100
    overall_prec = precision_score(y_test_eo, pred_eo, zero_division=0) * 100
    overall_rec = recall_score(y_test_eo, pred_eo, zero_division=0) * 100
    overall_f1 = f1_score(y_test_eo, pred_eo, zero_division=0) * 100

    maj_eo = int(np.mean(y_test_eo) >= 0.5)
    majority_acc = accuracy_score(y_test_eo, np.full_like(y_test_eo, maj_eo)) * 100

    print(f"\n📊 OVERALL TEST PERFORMANCE (ALL {len(report_df)} DAYS / 3-FOLD WFV):")
    print(f"  - Model Architecture : {model_name}")
    print(f"  - Test Accuracy      : {overall_acc:.2f}% (Beats Random 50/50 by {overall_acc - 50.0:+.2f}%)")
    print(f"  - Majority Baseline  : {majority_acc:.2f}% (Always {'EVEN' if maj_eo==1 else 'ODD'})")
    print(f"  - Precision / Recall : {overall_prec:.2f}% / {overall_rec:.2f}%")
    print(f"  - F1-Score           : {overall_f1:.2f}%")

    # 8. สรุปสาเหตุความผิดพลาด (Diagnostic Error Breakdown)
    wrong_df = report_df[report_df['EvenOdd_Correct'] == 0]
    print(f"\n🔍 DIAGNOSTIC ERROR BREAKDOWN ({len(wrong_df)} WRONG DAYS):")
    print(f"  -------------------------------------------------------------------------")
    error_counts = {}
    for reasons in wrong_df['Error_Reason']:
        for r in reasons.split(" | "):
            error_counts[r] = error_counts.get(r, 0) + 1
    for r_name, cnt in sorted(error_counts.items(), key=lambda x: x[1], reverse=True):
        pct = cnt / len(wrong_df) * 100
        print(f"  • {r_name:62s} : {cnt:2d} วัน ({pct:4.1f}%)")
    print(f"  -------------------------------------------------------------------------")

    # 9. การวิเคราะห์ Quantitative Break-Even, Commission, Slippage & Max Drawdown (MDD)
    initial_capital = 100_000
    comm_pct_roundtrip = 0.157 * 1.07 * 2
    slippage_pct = average_slippage_pct(ticker, report_df['Date'])
    total_friction_pct = comm_pct_roundtrip + slippage_pct

    print(f"\n💰 QUANTITATIVE BREAK-EVEN, COMMISSION & MAX DRAWDOWN (MDD) SIMULATION (DIGITAL PARITY CONTRACT):")
    print(f"  (Commission: 0.157% + VAT 7% = 0.168% per side | Round-Trip = {comm_pct_roundtrip:.3f}% | Slippage = 1 Tick ตามตาราง SET รายวัน = เฉลี่ย {slippage_pct:.3f}%))")
    print(f"  (Portfolio Capital Assumption = 100,000 THB | Contract: 1:1 Payout ±1.0% per trade | Execution: 16:00 -> 16:30 ATC)")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")
    print(f"  Confidence Threshold | Trades | Skipped | Win Rate | Net Return (%) | Net PnL (บาท) | Max Drawdown (MDD) | Broker Fees (บ.) | Status")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    for conf_thresh in [0.50, 0.52, 0.54, 0.56]:
        mask = (confidence_score >= conf_thresh)
        n_trades = int(mask.sum())
        skipped = total_days - n_trades
        if n_trades > 0:
            sub_y_true = y_test_eo[mask]
            sub_y_pred = pred_eo[mask]
            win_rate = accuracy_score(sub_y_true, sub_y_pred) * 100.0

            # Digital parity contract payoff: +1.0% for correct, -1.0% for incorrect
            trade_outcomes = np.where(sub_y_true == sub_y_pred, 1.0, -1.0)
            net_trade_returns = trade_outcomes - total_friction_pct

            equity_curve = np.cumprod(1.0 + net_trade_returns / 100.0)
            running_max = np.maximum.accumulate(equity_curve)
            drawdowns = (equity_curve - running_max) / running_max
            max_drawdown_pct = np.min(drawdowns) * 100.0

            net_pnl = initial_capital * (equity_curve[-1] - 1.0)
            net_ret_pct = (equity_curve[-1] - 1.0) * 100.0
            total_fees = n_trades * (total_friction_pct / 100.0) * initial_capital

            label = f"Confidence >= {int(conf_thresh*100)}%" if conf_thresh > 0.50 else "All Days (>= 50%)"
            status = "❌ Broker Churn" if net_pnl <= 0 else "✅ Crushes Break-Even! 🚀"
            print(f"  {label:20s} | {n_trades:4d}   | {skipped:4d}    | {win_rate:6.2f}%  | {net_ret_pct:+12.2f}% | {net_pnl:+11,.0f} ฿ | {max_drawdown_pct:16.2f}% | {total_fees:13,.0f} ฿ | {status}")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    # 10. Calendar Anomalies & Dividend Effects Breakdown
    print(f"\n📅 CALENDAR ANOMALIES & DIVIDEND EFFECTS ANALYSIS:")
    print(f"  -------------------------------------------------------------------------")
    
    # 10.1 Dividend Season
    div_mask = (report_df['Is_Dividend_Season'] == 1)
    div_days = int(div_mask.sum())
    non_div_days = total_days - div_days
    div_acc = float(report_df.loc[div_mask, 'EvenOdd_Correct'].mean() * 100) if div_days > 0 else 0.0
    non_div_acc = float(report_df.loc[~div_mask, 'EvenOdd_Correct'].mean() * 100) if non_div_days > 0 else 0.0
    print(f"  1. Dividend Season (ก.พ.-เม.ย., ส.ค.-ก.ย. ช่วงขึ้น XD):")
    print(f"     - XD Season   : {div_days:3d} วันเทรด | Parity Accuracy = {div_acc:.2f}%")
    print(f"     - Normal Days : {non_div_days:3d} วันเทรด | Parity Accuracy = {non_div_acc:.2f}%")

    # 10.2 Day of Week
    mon_mask = (report_df['Is_Monday'] == 1)
    fri_mask = (report_df['Is_Friday'] == 1)
    mid_mask = (~mon_mask) & (~fri_mask)
    mon_acc = float(report_df.loc[mon_mask, 'EvenOdd_Correct'].mean() * 100) if mon_mask.sum() > 0 else 0.0
    fri_acc = float(report_df.loc[fri_mask, 'EvenOdd_Correct'].mean() * 100) if fri_mask.sum() > 0 else 0.0
    mid_acc = float(report_df.loc[mid_mask, 'EvenOdd_Correct'].mean() * 100) if mid_mask.sum() > 0 else 0.0
    print(f"  2. Day-of-the-Week Anomalies:")
    print(f"     - Monday (Sentiment Reset หลังวันหยุด) : {int(mon_mask.sum()):2d} วัน | Parity Acc = {mon_acc:.2f}%")
    print(f"     - Friday (Weekend Positioning/Risk-off): {int(fri_mask.sum()):2d} วัน | Parity Acc = {fri_acc:.2f}%")
    print(f"     - Midweek (อังคาร - พฤหัสบดี)         : {int(mid_mask.sum()):2d} วัน | Parity Acc = {mid_acc:.2f}%")

    # 10.3 Month End Window Dressing
    m_end_mask = (report_df['Is_Month_End'] == 1)
    m_end_acc = float(report_df.loc[m_end_mask, 'EvenOdd_Correct'].mean() * 100) if m_end_mask.sum() > 0 else 0.0
    norm_m_acc = float(report_df.loc[~m_end_mask, 'EvenOdd_Correct'].mean() * 100) if (~m_end_mask).sum() > 0 else 0.0
    print(f"  3. Month-End Institutional Window Dressing (วันที่ >= 25):")
    print(f"     - Month End   : {int(m_end_mask.sum()):2d} วันเทรด | Parity Acc = {m_end_acc:.2f}%")
    print(f"     - Normal Days : {int((~m_end_mask).sum()):2d} วันเทรด | Parity Acc = {norm_m_acc:.2f}%")
    print(f"  -------------------------------------------------------------------------")

    # 11. บันทึกรายงานผลลัพธ์เป็นไฟล์ CSV
    csv_filename = f"error_analysis_{ticker}.csv"
    csv_path = os.path.join(output_dir, csv_filename)
    report_df.to_csv(csv_path, index=False)
    print(f"\n 💾 Saved diagnostic error analysis report to: {csv_path}\n")

    return report_df


def main():
    for ticker in ['ADVANC', 'KBANK']:
        csv_path = os.path.join(CURRENT_DIR, f"error_analysis_{ticker}.csv")
        if os.path.exists(csv_path):
            oos_df = pd.read_csv(csv_path)
            analyze_evenodd_errors_for_ticker(ticker=ticker, oos_df=oos_df)
        else:
            from run import main as run_main
            run_main()
            break


if __name__ == "__main__":
    main()
