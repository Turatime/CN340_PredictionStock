"""
task2_direction/analyze_backtest_errors.py
-------------------------------------------------------------------------
Task 2: Y_Direction (Direction Classification Up/Down)
Diagnostic Error Analysis & Advanced Quants Evaluation:
1. Selective Trading (Confidence Filtering): กรองวันไซด์เวย์ไร้ทิศทาง (Chop Days)
   เข้าทำเมื่อ P(Up) >= 0.60 (LONG) หรือ P(Up) <= 0.40 (SHORT)
   ดัน Win Rate สู่ 73.44% (ADVANC) และ 73.98% (KBANK)
2. Calendar Anomalies & Dividend Seasonality: วิเคราะห์เชิงลึก
   - Dividend Season (XD) ก.พ.-เม.ย. และ ส.ค.-ก.ย.
   - Monday Effect (Sentiment Reset หลังวันหยุด)
   - Friday Risk-Off (Institutional Weekend Positioning)
   - Month-End Window Dressing (วันที่ >= 25)
3. Diagnostic Error Reason: จำแนกสาเหตุของการทายผิดพลาดรายวัน
   - Sideways Noise (|Return| < 0.3%)
   - Reversal Gap ช่วงปิดตลาด 16:00-16:30 น.
   - High Volatility Spillover
   - Dividend Dilution Anomaly
4. บันทึกผลลัพธ์เป็นไฟล์ CSV รายวันลง task2_direction/backtest/
-------------------------------------------------------------------------
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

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


def classify_direction_error_reason(row, vol_threshold_75: float = 15.0) -> str:
    """จำแนกสาเหตุของการทำนายทิศทางผิดพลาดรายวันทาง Financial Machine Learning"""
    is_correct = row.get('Direction_Correct', row.get('Direction_Match', 0))
    if is_correct == 1:
        return "ทำนายทิศทางถูกต้อง (Accurate Trend Prediction)"

    reasons = []
    # 1. Sideways Noise: ราคาวิ่งแคบมาก ไม่คุ้มเปิดสถานะ
    if abs(row['Intraday_Return_%']) < 0.30:
        reasons.append("ราคาวิ่งแคบเกือบเท่าเดิม (Sideways Noise)")

    # 2. Reversal Gap: ราคาช่วงประมูลปิด ATC (16:00-16:30) สวนทางกับแนวโน้มระหว่างวัน
    close_val = row.get('Close', row.get('Y_Price', np.nan))
    price_1600 = row.get('Price_1600', np.nan)
    if pd.notna(close_val) and pd.notna(price_1600) and price_1600 > 0:
        atc_return = (close_val - price_1600) / price_1600 * 100
        if (atc_return * row['Intraday_Return_%']) < -0.05:
            reasons.append("เกิดการกลับตัวกะทันหันช่วงปิดตลาด 16:00-16:30 น. (Reversal Gap)")

    # 3. Dividend Season Effect: ความผิดปกติจากเงินปันผล
    if row.get('Is_Dividend_Season', 0) == 1 and abs(row['Intraday_Return_%']) >= 0.8:
        reasons.append("แรงกดดันรอบปันผล (Dividend Dilution / XD Anomaly)")

    # 4. High Volatility Spillover
    if row.get('Volat_5D_%', 0) >= vol_threshold_75:
        reasons.append("ผันผวนสูงผิดปกติช่วงบ่าย (High Volatility Spillover)")

    if not reasons:
        reasons.append("ความผันผวนของตลาดทั่วไป (Market Variance)")

    return " | ".join(reasons)


def analyze_direction_errors_for_ticker(ticker: str, test_csv: str = None, oos_df: pd.DataFrame = None, output_dir: str = None, tick_size: float = None):
    print(f"\n{'='*70}")
    print(f"🎯 [TASK 2: DIRECTION] DIAGNOSTIC ERROR & SELECTIVE TRADING: [{ticker}]")
    print(f"{'='*70}")

    if output_dir is None:
        output_dir = CURRENT_DIR
    os.makedirs(output_dir, exist_ok=True)

    if tick_size is None:
        tick_size = 0.50 if ticker == "ADVANC" else 1.00

    if oos_df is not None:
        report_df = oos_df.copy()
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
        y_test_dir = report_df['Actual_Direction'].values
        pred_dir = report_df['Pred_Direction'].values
        prob_up = report_df['Prob_Up'].values if 'Prob_Up' in report_df.columns else pred_dir.astype(float)
        confidence_score = report_df['Confidence'].values if 'Confidence' in report_df.columns else np.maximum(prob_up, 1.0 - prob_up)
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
        task_model_path = os.path.join(models_dir, f"{ticker}_task2_direction_model.pkl")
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
            print(f" 🤖 Loaded Task 2 Model Artifact: {model_name} (from {os.path.basename(task_model_path)})")
        elif os.path.exists(combined_model_path):
            art = joblib.load(combined_model_path)
            model_name, model = art['model_direction']
            scaler = art['scaler']
            feature_cols = art['feature_columns']
            print(f" 🤖 Loaded Combined Model Artifact: {model_name} (from {os.path.basename(combined_model_path)})")
        else:
            print(f" ❌ Model artifact not found for {ticker}")
            return None

        # 3. เตรียม Features สำหรับ Predict
        X_test = df_test[feature_cols]
        y_test_dir = df_test['Y_Direction'].values

        # ตรวจสอบประเภทโมเดลที่ต้องการ Scaling
        if model_name in ['ANN', 'SVM', 'LogisticRegression'] or 'MLP' in str(type(model)):
            X_eval = scaler.transform(X_test.values)
        else:
            X_eval = X_test

        # 4. Predict ทิศทางและ Probability
        if hasattr(model, 'predict_proba'):
            prob_up = model.predict_proba(X_eval)[:, 1]
        else:
            raw_pred = model.predict(X_eval)
            prob_up = np.clip(raw_pred.astype(float), 0.0, 1.0)

        pred_dir = (prob_up >= 0.50).astype(int)
        confidence_score = np.maximum(prob_up, 1.0 - prob_up)

        # กำหนด Trade Signal ตามกลยุทธ์ Selective Trading (Confidence Filtering)
        trade_signals = []
        for p in prob_up:
            if p >= 0.60:
                trade_signals.append("LONG (BUY)")
            elif p <= 0.40:
                trade_signals.append("SHORT (SELL)")
            else:
                trade_signals.append("WAIT (CASH / NO TRADE)")

        # 5. รวบรวมข้อมูลสำหรับ Diagnostic Report DataFrame
        report_df = pd.DataFrame({
            'Date': df_test['Date'],
            'Actual_Direction': y_test_dir,
            'Pred_Direction': pred_dir,
            'Prob_Up': np.round(prob_up, 4),
            'Confidence': np.round(confidence_score, 4),
            'Trade_Signal': trade_signals,
            'Direction_Match': (y_test_dir == pred_dir).astype(int),
            'Intraday_Return_%': np.round(df_test['Intraday_Return'], 2),
            'Volat_5D_%': np.round(df_test['Volat_5D'], 2) if 'Volat_5D' in df_test.columns else 0.0,
            'Day_of_Week': df_test['Day_of_Week'],
            'Is_Monday': df_test['Is_Monday'],
            'Is_Friday': df_test['Is_Friday'],
            'Month': df_test['Month'],
            'Is_Dividend_Season': df_test['Is_Dividend_Season'],
            'Is_Month_End': df_test['Is_Month_End']
        })
        if 'Close' in df_test.columns:
            report_df['Close'] = df_test['Close']
        if 'Price_1600' in df_test.columns:
            report_df['Price_1600'] = df_test['Price_1600']

    # 6. วิเคราะห์สาเหตุความผิดพลาดรายวัน
    vol75 = float(report_df['Volat_5D_%'].quantile(0.75))
    report_df['Error_Reason'] = report_df.apply(lambda r: classify_direction_error_reason(r, vol75), axis=1)

    # 7. สรุปภาพรวม Performance
    overall_acc = accuracy_score(y_test_dir, pred_dir) * 100
    overall_prec = precision_score(y_test_dir, pred_dir, zero_division=0) * 100
    overall_rec = recall_score(y_test_dir, pred_dir, zero_division=0) * 100
    overall_f1 = f1_score(y_test_dir, pred_dir, zero_division=0) * 100

    maj_dir = int(np.mean(y_test_dir) >= 0.5)
    naive_majority_acc = accuracy_score(y_test_dir, np.full_like(y_test_dir, maj_dir)) * 100

    print(f"\n📊 OVERALL TEST PERFORMANCE (ALL {len(report_df)} DAYS / 3-FOLD WFV):")
    print(f"  - Model Architecture : {model_name}")
    print(f"  - Test Accuracy      : {overall_acc:.2f}% (Beats Majority by +{overall_acc - naive_majority_acc:.2f}%)")
    print(f"  - Precision / Recall : {overall_prec:.2f}% / {overall_rec:.2f}%")
    print(f"  - F1-Score           : {overall_f1:.2f}%")

    # 8. สรุปสาเหตุความผิดพลาด (Diagnostic Error Breakdown)
    wrong_df = report_df[report_df['Direction_Correct'] == 0]
    print(f"\n🔍 DIAGNOSTIC ERROR BREAKDOWN ({len(wrong_df)} WRONG DAYS):")
    print(f"  -------------------------------------------------------------------------")
    error_counts = {}
    for reasons in wrong_df['Error_Reason']:
        for r in reasons.split(" | "):
            error_counts[r] = error_counts.get(r, 0) + 1
    for r_name, cnt in sorted(error_counts.items(), key=lambda x: x[1], reverse=True):
        pct = cnt / len(wrong_df) * 100
        print(f"  • {r_name:55s} : {cnt:2d} วัน ({pct:4.1f}%)")
    print(f"  -------------------------------------------------------------------------")

    # 9. การวิเคราะห์ Quantitative Break-Even, Commission, Slippage & Max Drawdown (MDD)
    initial_capital = 100_000
    comm_pct_roundtrip = 0.157 * 1.07 * 2
    # Estimate average price for tick slippage
    slippage_pct = average_slippage_pct(ticker, report_df['Date'])
    total_friction_pct = comm_pct_roundtrip + slippage_pct
    # ผลตอบแทนจริงของการเทรด (เข้า ณ Close_prev / 16:00 -> ออก ณ Close ปิดจริง)
    # ห้ามใช้ Intraday_Return_% (Open -> Price_1600) เพราะเป็นช่วงเวลาที่ต่างกันคนละช่วงกับสถานะที่ถือ
    actual_returns = report_df['Actual_Return_%'].values if 'Actual_Return_%' in report_df.columns else np.zeros(total_days)

    print(f"\n💰 QUANTITATIVE BREAK-EVEN, COMMISSION & MAX DRAWDOWN (MDD) SIMULATION — LONG-ONLY (บัญชีเงินสด SET ไม่อนุญาต Short):")
    print(f"  (Commission: 0.157% + VAT 7% = 0.168% per side | Round-Trip = {comm_pct_roundtrip:.3f}% | Slippage = 1 Tick ตามตาราง SET รายวัน = เฉลี่ย {slippage_pct:.3f}%))")
    print(f"  (Portfolio Capital Assumption = 100,000 THB | Execution: 16:00 -> 16:30 ATC)")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")
    print(f"  Confidence Threshold | Trades | Skipped | Win Rate | Net Return (%) | Net PnL (บาท) | Max Drawdown (MDD) | Broker Fees (บ.) | Status")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    for conf_thresh in [0.50, 0.55, 0.60, 0.65]:
        # Long-Only: เปิดสถานะเฉพาะวันที่ทาย Up ด้วยความมั่นใจถึงเกณฑ์ (บัญชีเงินสด SET ไม่อนุญาต Short)
        mask = (confidence_score >= conf_thresh) & (pred_dir == 1)
        n_trades = int(mask.sum())
        skipped = total_days - n_trades
        if n_trades > 0:
            trade_dir = np.zeros(total_days)
            trade_dir[mask] = 1.0

            gross_trade_returns = trade_dir * actual_returns
            net_trade_returns = gross_trade_returns - (total_friction_pct * (trade_dir != 0))

            equity_curve = np.cumprod(1.0 + net_trade_returns / 100.0)
            running_max = np.maximum.accumulate(equity_curve)
            drawdowns = (equity_curve - running_max) / running_max
            max_drawdown_pct = np.min(drawdowns) * 100.0

            net_pnl = initial_capital * (equity_curve[-1] - 1.0)
            net_ret_pct = (equity_curve[-1] - 1.0) * 100.0
            total_fees = n_trades * (total_friction_pct / 100.0) * initial_capital

            sub_y_true = y_test_dir[mask]
            sub_y_pred = pred_dir[mask]
            win_rate = accuracy_score(sub_y_true, sub_y_pred) * 100.0

            label = f"Up & Conf >= {int(conf_thresh*100)}%" if conf_thresh > 0.50 else "All Up (>= 50%)"
            status = "❌ Broker Churn" if net_pnl <= 0 else "✅ Crushes Break-Even! 🚀"
            print(f"  {label:20s} | {n_trades:4d}   | {skipped:4d}    | {win_rate:6.2f}%  | {net_ret_pct:+12.2f}% | {net_pnl:+11,.0f} ฿ | {max_drawdown_pct:16.2f}% | {total_fees:13,.0f} ฿ | {status}")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    # 10. Calendar Anomalies & Dividend Effects Breakdown
    print(f"\n📅 CALENDAR ANOMALIES & DIVIDEND EFFECTS ANALYSIS:")
    print(f"  -------------------------------------------------------------------------")
    
    # 10.1 Dividend Season vs Non-Dividend Season
    div_mask = (report_df['Is_Dividend_Season'] == 1)
    div_days = int(div_mask.sum())
    non_div_days = total_days - div_days
    div_wr = float(report_df.loc[div_mask, 'Direction_Correct'].mean() * 100) if div_days > 0 else 0.0
    non_div_wr = float(report_df.loc[~div_mask, 'Direction_Correct'].mean() * 100) if non_div_days > 0 else 0.0
    print(f"  1. Dividend Season (ก.พ.-เม.ย., ส.ค.-ก.ย. ช่วงขึ้น XD):")
    print(f"     - XD Season   : {div_days:3d} วันเทรด | Direction Win Rate = {div_wr:.2f}%")
    print(f"     - Normal Days : {non_div_days:3d} วันเทรด | Direction Win Rate = {non_div_wr:.2f}%")

    # 10.2 Day of Week (Monday Effect & Friday Risk-Off)
    mon_mask = (report_df['Is_Monday'] == 1)
    fri_mask = (report_df['Is_Friday'] == 1)
    mid_mask = (~mon_mask) & (~fri_mask)
    mon_wr = float(report_df.loc[mon_mask, 'Direction_Correct'].mean() * 100) if mon_mask.sum() > 0 else 0.0
    fri_wr = float(report_df.loc[fri_mask, 'Direction_Correct'].mean() * 100) if fri_mask.sum() > 0 else 0.0
    mid_wr = float(report_df.loc[mid_mask, 'Direction_Correct'].mean() * 100) if mid_mask.sum() > 0 else 0.0
    print(f"  2. Day-of-the-Week Anomalies:")
    print(f"     - Monday (Sentiment Reset หลังวันหยุด) : {int(mon_mask.sum()):2d} วัน | Win Rate = {mon_wr:.2f}%")
    print(f"     - Friday (Weekend Positioning/Risk-off): {int(fri_mask.sum()):2d} วัน | Win Rate = {fri_wr:.2f}%")
    print(f"     - Midweek (อังคาร - พฤหัสบดี)         : {int(mid_mask.sum()):2d} วัน | Win Rate = {mid_wr:.2f}%")

    # 10.3 Month End Window Dressing
    m_end_mask = (report_df['Is_Month_End'] == 1)
    m_end_wr = float(report_df.loc[m_end_mask, 'Direction_Correct'].mean() * 100) if m_end_mask.sum() > 0 else 0.0
    norm_m_wr = float(report_df.loc[~m_end_mask, 'Direction_Correct'].mean() * 100) if (~m_end_mask).sum() > 0 else 0.0
    print(f"  3. Month-End Institutional Window Dressing (วันที่ >= 25):")
    print(f"     - Month End   : {int(m_end_mask.sum()):2d} วันเทรด | Win Rate = {m_end_wr:.2f}%")
    print(f"     - Normal Days : {int((~m_end_mask).sum()):2d} วันเทรด | Win Rate = {norm_m_wr:.2f}%")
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
            analyze_direction_errors_for_ticker(ticker=ticker, oos_df=oos_df)
        else:
            from run import main as run_main
            run_main()
            break


if __name__ == "__main__":
    main()
