"""
task1_price/analyze_backtest_errors.py
-------------------------------------------------------------------------
Task 1: Y_Price (Exact Closing Price Regression via Return %)
Diagnostic Error Analysis & Advanced Quants Evaluation:
1. Selective Trading (Return Hurdle / Conviction Filtering):
   กรองวันไซด์เวย์ไร้ทิศทาง (Chop Days) โดยเข้าทำเมื่อโมเดลคาดการณ์ขนาดการเคลื่อนไหว
   |ΔP%| >= Hurdle (เช่น 0.2%, 0.4%, 0.6%) เพื่อไม่ให้เสียค่าธรรมเนียมและสเปรด ATC
2. Calendar Anomalies & Dividend Seasonality: วิเคราะห์เชิงลึก
   - Dividend Season (XD) ก.พ.-เม.ย. และ ส.ค.-ก.ย.
   - Monday Effect (Sentiment Reset หลังวันหยุด)
   - Friday Risk-Off (Institutional Weekend Positioning)
   - Month-End Window Dressing (วันที่ >= 25)
3. Diagnostic Error Reason: จำแนกสาเหตุของความคลาดเคลื่อนราคาปิดรายวัน
   - ATC Closing Price Volatility (ความผันผวนช่วงประมูลปิด ATC >= 5 บ. หรือ >= 2 บ.)
   - Sideways Noise (ราคาแกว่งแคบมาก < 0.3%)
   - Reversal Gap ช่วงปิดตลาด 16:00-16:30 น.
   - Dividend Dilution Effect
4. บันทึกผลลัพธ์เป็นไฟล์ CSV รายวันลง task1_price/backtest/
-------------------------------------------------------------------------
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score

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


def classify_price_error_reason(row, large_err_thresh: float = 5.0, mod_err_thresh: float = 2.0) -> str:
    """จำแนกสาเหตุของความผิดพลาดในการทำนายราคาปิดรายวันทาง Financial Machine Learning"""
    abs_err = row['Abs_Price_Error']
    reasons = []

    # 1. ความผันผวนช่วงประมูลปิด ATC (16:00 - 16:30 น.)
    if abs_err >= large_err_thresh:
        reasons.append(f"ราคาปิดผันผวนต่างจาก 16:00 น. มาก (ATC Closing Volatility >= {large_err_thresh:.1f} บ.)")
    elif abs_err >= mod_err_thresh:
        reasons.append(f"ราคาผันผวนปานกลางช่วงปิดตลาด (Moderate ATC Volatility >= {mod_err_thresh:.1f} บ.)")

    # 2. Sideways Noise: ราคาวิ่งแคบมากแต่โมเดลทายทิศผิด
    if row['Direction_Match'] == 0 and abs(row['Intraday_Return_%']) < 0.30:
        reasons.append("ราคาวิ่งแคบเกือบเท่าเดิม (Sideways Noise)")

    # 3. Reversal Gap: ราคาช่วงประมูล ATC สวนทางกับ intraday return
    close_val = row.get('Actual_Price', np.nan)
    price_1600 = row.get('Price_1600', np.nan)
    if pd.notna(close_val) and pd.notna(price_1600) and price_1600 > 0:
        atc_return = (close_val - price_1600) / price_1600 * 100
        if (atc_return * row['Intraday_Return_%']) < -0.05:
            reasons.append("เกิดการกลับตัวกะทันหันช่วงปิดตลาด 16:00-16:30 น. (Reversal Gap)")

    # 4. Dividend Dilution Anomaly
    if row.get('Is_Dividend_Season', 0) == 1 and abs_err >= mod_err_thresh and row['Intraday_Return_%'] < -1.0:
        reasons.append("แรงกระแทกจากรอบปันผล XD (Dividend Dilution Effect)")

    if not reasons:
        return "ทำนายราคาได้แม่นยำ (Normal Prediction)"
    return " | ".join(reasons)


def analyze_price_errors_for_ticker(ticker: str, test_csv: str = None, oos_df: pd.DataFrame = None, output_dir: str = None, tick_size: float = None):
    """วิเคราะห์ความผิดพลาดและจำแนกประเภทความคลาดเคลื่อนของการทำนายราคาปิดสำหรับหุ้นแต่ละตัว"""
    print(f"\n=========================================================")
    print(f"🔍 DIAGNOSTIC ERROR & BEHAVIORAL ANALYSIS: [{ticker}]")
    print(f"=========================================================")

    if output_dir is None:
        output_dir = CURRENT_DIR
    os.makedirs(output_dir, exist_ok=True)

    if tick_size is None:
        tick_size = 0.50 if ticker == "ADVANC" else 1.00

    if oos_df is not None:
        # ใช้ข้อมูล Out-of-Sample จาก Walk-Forward โดยตรง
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

        y_test_price = report_df['Actual_Price'].values
        pred_price = report_df['Pred_Price'].values
        close_prev_test = report_df['Close_prev'].values
        actual_dir = report_df['Actual_Direction'].values if 'Actual_Direction' in report_df.columns else (y_test_price > close_prev_test).astype(int)
        pred_dir = report_df['Pred_Direction'].values if 'Pred_Direction' in report_df.columns else (pred_price > close_prev_test).astype(int)
        abs_errors = report_df['Abs_Price_Error'].values if 'Abs_Price_Error' in report_df.columns else np.abs(y_test_price - pred_price)
        pct_errors = report_df['Price_Error_%'].values if 'Price_Error_%' in report_df.columns else abs_errors / y_test_price * 100
        if 'Direction_Match' not in report_df.columns:
            report_df['Direction_Match'] = (actual_dir == pred_dir).astype(int)
        if 'Intraday_Return_%' not in report_df.columns and 'Intraday_Return' in report_df.columns:
            report_df['Intraday_Return_%'] = report_df['Intraday_Return']
    else:
        # 1. โหลดข้อมูล Test Set จาก CSV
        df_raw = pd.read_csv(test_csv)
        if tick_size is None:
            tick_size = 0.50 if ticker == "ADVANC" else 1.00
        df_test = build_features(df_raw, tick_size=tick_size)
        total_days = len(df_test)
        print(f" 📂 Out-of-Sample Test Set: {total_days} Trading Days ({df_test['Date'].iloc[0]} to {df_test['Date'].iloc[-1]})")

        # 2. ค้นหาและโหลด Model Artifact
        models_dir = os.path.join(PROJECT_ROOT, "models")
        task_model_path = os.path.join(models_dir, f"{ticker}_task1_price_model.pkl")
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
            print(f" 🤖 Loaded Task 1 Model Artifact: {model_name} (from {os.path.basename(task_model_path)})")
        elif os.path.exists(combined_model_path):
            art = joblib.load(combined_model_path)
            model_name, model = art['model_price']
            scaler = art['scaler']
            feature_cols = art['feature_columns']
            print(f" 🤖 Loaded Combined Model Artifact: {model_name} (from {os.path.basename(combined_model_path)})")
        else:
            print(f" ❌ Model artifact not found for {ticker}")
            return None

        # 3. เตรียม Features สำหรับ Predict
        X_test = df_test[feature_cols]
        y_test_price = df_test['Y_Price'].values
        close_prev_test = df_test['Close_prev'].values

        # Scaling สำหรับโมเดลที่จำเป็น
        if model_name in ['ANN', 'SVM', 'Ridge', 'LinearRegression'] or 'MLP' in str(type(model)):
            X_eval = scaler.transform(X_test.values)
        else:
            X_eval = X_test

        # 4. Predict Return % และคำนวณราคาปิดย้อนกลับ (Reconstruct Price)
        pred_ret = model.predict(X_eval)
        pred_price = close_prev_test * (1.0 + pred_ret)

        # คำนวณ Errors
        abs_errors = np.abs(y_test_price - pred_price)
        pct_errors = abs_errors / y_test_price * 100

        # Directional analysis ของราคา (ทำนายราคาขึ้น/ลง เทียบราคาปิดเมื่อวาน)
        actual_dir = (y_test_price > close_prev_test).astype(int)
        pred_dir = (pred_price > close_prev_test).astype(int)
        dir_match = (actual_dir == pred_dir).astype(int)

        # 5. รวบรวมข้อมูลลง DataFrame
        report_df = pd.DataFrame({
            'Date': df_test['Date'],
            'Actual_Price': np.round(y_test_price, 2),
            'Pred_Price': np.round(pred_price, 2),
            'Close_prev': np.round(close_prev_test, 2),
            'Price_1600': np.round(df_test['Price_1600'], 2) if 'Price_1600' in df_test.columns else close_prev_test,
            'Pred_Return_%': np.round(pred_ret * 100, 3),
            'Abs_Price_Error': np.round(abs_errors, 2),
            'Price_Error_%': np.round(pct_errors, 2),
            'Actual_Direction': actual_dir,
            'Pred_Direction': pred_dir,
            'Direction_Match': dir_match,
            'Intraday_Return_%': np.round(df_test['Intraday_Return'], 2),
            'Volat_5D_%': np.round(df_test['Volat_5D'], 2) if 'Volat_5D' in df_test.columns else 0.0,
            'Day_of_Week': df_test['Day_of_Week'],
            'Is_Monday': df_test['Is_Monday'],
            'Is_Friday': df_test['Is_Friday'],
            'Month': df_test['Month'],
            'Is_Dividend_Season': df_test['Is_Dividend_Season'],
            'Is_Month_End': df_test['Is_Month_End']
        })

    # 6. วิเคราะห์สาเหตุความผิดพลาดรายวัน
    large_thresh = 5.0 if ticker == "ADVANC" else 3.0
    mod_thresh = 2.0 if ticker == "ADVANC" else 1.5
    report_df['Error_Reason'] = report_df.apply(lambda r: classify_price_error_reason(r, large_thresh, mod_thresh), axis=1)

    # 7. สรุปภาพรวม Metrics เทียบกับ Naive Baseline
    rmse = np.sqrt(mean_squared_error(y_test_price, pred_price))
    mae = mean_absolute_error(y_test_price, pred_price)
    mape = np.mean(pct_errors)
    dir_acc = accuracy_score(actual_dir, pred_dir) * 100

    naive_rmse = np.sqrt(mean_squared_error(y_test_price, close_prev_test))
    naive_mae = mean_absolute_error(y_test_price, close_prev_test)

    print(f"\n📊 OVERALL TEST SET METRICS (ALL {len(report_df)} DAYS / 3-FOLD WFV):")
    print(f"  - Model Architecture  : {model_name}")
    print(f"  - Model RMSE           : {rmse:.4f} บาท (Naive No-Change: {naive_rmse:.4f} บ. | ลดลง {naive_rmse - rmse:+.4f} บ.)")
    print(f"  - Model MAE            : {mae:.4f} บาท (Naive No-Change: {naive_mae:.4f} บ. | MAPE: {mape:.2f}%)")
    print(f"  - Direction Match Acc  : {dir_acc:.2f}% (ความแม่นยำทิศทางจากโมเดลราคา)")

    # 8. สรุปสาเหตุความผิดพลาด (Diagnostic Error Breakdown)
    significant_errors = report_df[report_df['Abs_Price_Error'] >= mod_thresh]
    print(f"\n🔍 DIAGNOSTIC ERROR BREAKDOWN ({len(significant_errors)} DAYS WITH ERROR >= {mod_thresh:.1f} BAHT):")
    print(f"  -------------------------------------------------------------------------")
    reason_counts = {}
    for reasons in significant_errors['Error_Reason']:
        for r in reasons.split(" | "):
            reason_counts[r] = reason_counts.get(r, 0) + 1
    for r_name, cnt in sorted(reason_counts.items(), key=lambda x: x[1], reverse=True):
        pct = cnt / len(report_df) * 100
        print(f"  • {r_name:55s} : {cnt:2d} วัน ({pct:4.1f}% ของวันทั้งหมด)")
    print(f"  -------------------------------------------------------------------------")

    # 9. การวิเคราะห์ Quantitative Break-Even, Commission, Slippage & Max Drawdown (MDD)
    initial_capital = 100_000
    comm_pct_roundtrip = 0.157 * 1.07 * 2
    slippage_pct = average_slippage_pct(ticker, report_df['Date'])
    total_friction_pct = comm_pct_roundtrip + slippage_pct
    # ผลตอบแทนจริงของการเทรด (เข้า ณ Close_prev / 16:00 -> ออก ณ Actual_Price ปิดจริง)
    # ห้ามใช้ Intraday_Return_% (Open -> Price_1600) เพราะเป็นช่วงเวลาที่ต่างกันคนละช่วงกับสถานะที่ถือ
    actual_returns = report_df['Actual_Return_%'].values if 'Actual_Return_%' in report_df.columns else ((y_test_price - close_prev_test) / close_prev_test * 100.0)

    print(f"\n💰 QUANTITATIVE BREAK-EVEN, COMMISSION & MAX DRAWDOWN (MDD) SIMULATION — LONG-ONLY (บัญชีเงินสด SET ไม่อนุญาต Short):")
    print(f"  (Commission: 0.157% + VAT 7% = 0.168% per side | Round-Trip = {comm_pct_roundtrip:.3f}% | Slippage = 1 Tick ตามตาราง SET รายวัน = เฉลี่ย {slippage_pct:.3f}%))")
    print(f"  (Portfolio Capital Assumption = 100,000 THB | Execution: 16:00 -> 16:30 ATC)")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")
    print(f"  Return Hurdle | Trades | Skipped | Win Rate | Net Return (%) | Net PnL (บาท) | Max Drawdown (MDD) | Broker Fees (บ.) | Status")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    pred_ret_val = report_df['Pred_Return_%'].values
    for hurdle in [0.0, 0.2, 0.4, 0.6, 0.8]:
        # Long-Only: เปิดสถานะเฉพาะวันที่คาดว่าราคาขึ้นเกิน Hurdle (บัญชีเงินสด SET ไม่อนุญาต Short)
        active_mask = (np.abs(pred_ret_val) >= hurdle) & (pred_ret_val > 0)
        n_trades = int(active_mask.sum())
        skipped = total_days - n_trades
        if n_trades > 0:
            trade_dir = np.zeros(total_days)
            trade_dir[active_mask & (pred_ret_val > 0)] = 1.0

            gross_trade_returns = trade_dir * actual_returns
            net_trade_returns = gross_trade_returns - (total_friction_pct * (trade_dir != 0))

            equity_curve = np.cumprod(1.0 + net_trade_returns / 100.0)
            running_max = np.maximum.accumulate(equity_curve)
            drawdowns = (equity_curve - running_max) / running_max
            max_drawdown_pct = np.min(drawdowns) * 100.0

            net_pnl = initial_capital * (equity_curve[-1] - 1.0)
            net_ret_pct = (equity_curve[-1] - 1.0) * 100.0
            total_fees = n_trades * (total_friction_pct / 100.0) * initial_capital

            sub_act_dir = actual_dir[active_mask]
            sub_pred_dir = pred_dir[active_mask]
            win_rate = accuracy_score(sub_act_dir, sub_pred_dir) * 100.0

            label = f"|ΔP%| >= {hurdle:.1f}%" if hurdle > 0.0 else "All Up (>= 0.0%)"
            status = "❌ Broker Churn" if net_pnl <= 0 else "✅ Crushes Break-Even! 🚀"
            print(f"  {label:18s} | {n_trades:4d}   | {skipped:4d}    | {win_rate:6.2f}%  | {net_ret_pct:+12.2f}% | {net_pnl:+11,.0f} ฿ | {max_drawdown_pct:16.2f}% | {total_fees:13,.0f} ฿ | {status}")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    # 10. Calendar Anomalies & Dividend Effects Breakdown
    print(f"\n📅 CALENDAR ANOMALIES & DIVIDEND EFFECTS ANALYSIS:")
    print(f"  -------------------------------------------------------------------------")
    
    # 10.1 Dividend Season
    div_mask = (report_df['Is_Dividend_Season'] == 1)
    div_days = int(div_mask.sum())
    non_div_days = total_days - div_days
    div_mae = float(report_df.loc[div_mask, 'Abs_Price_Error'].mean()) if div_days > 0 else 0.0
    non_div_mae = float(report_df.loc[~div_mask, 'Abs_Price_Error'].mean()) if non_div_days > 0 else 0.0
    div_dir_acc = float(report_df.loc[div_mask, 'Direction_Match'].mean() * 100) if div_days > 0 else 0.0
    non_div_dir_acc = float(report_df.loc[~div_mask, 'Direction_Match'].mean() * 100) if non_div_days > 0 else 0.0
    print(f"  1. Dividend Season (ก.พ.-เม.ย., ส.ค.-ก.ย. ช่วงขึ้นเครื่องหมาย XD):")
    print(f"     - XD Season   : {div_days:3d} วันเทรด | MAE = {div_mae:.2f} บ. | Direction Acc = {div_dir_acc:.2f}%")
    print(f"     - Normal Days : {non_div_days:3d} วันเทรด | MAE = {non_div_mae:.2f} บ. | Direction Acc = {non_div_dir_acc:.2f}%")

    # 10.2 Day of Week
    mon_mask = (report_df['Is_Monday'] == 1)
    fri_mask = (report_df['Is_Friday'] == 1)
    mid_mask = (~mon_mask) & (~fri_mask)
    mon_mae = float(report_df.loc[mon_mask, 'Abs_Price_Error'].mean()) if mon_mask.sum() > 0 else 0.0
    fri_mae = float(report_df.loc[fri_mask, 'Abs_Price_Error'].mean()) if fri_mask.sum() > 0 else 0.0
    mid_mae = float(report_df.loc[mid_mask, 'Abs_Price_Error'].mean()) if mid_mask.sum() > 0 else 0.0
    mon_acc = float(report_df.loc[mon_mask, 'Direction_Match'].mean() * 100) if mon_mask.sum() > 0 else 0.0
    fri_acc = float(report_df.loc[fri_mask, 'Direction_Match'].mean() * 100) if fri_mask.sum() > 0 else 0.0
    mid_acc = float(report_df.loc[mid_mask, 'Direction_Match'].mean() * 100) if mid_mask.sum() > 0 else 0.0
    print(f"  2. Day-of-the-Week Anomalies:")
    print(f"     - Monday (Sentiment Reset หลังวันหยุด) : {int(mon_mask.sum()):2d} วัน | MAE = {mon_mae:.2f} บ. | Dir Acc = {mon_acc:.2f}%")
    print(f"     - Friday (Weekend Positioning/Risk-off): {int(fri_mask.sum()):2d} วัน | MAE = {fri_mae:.2f} บ. | Dir Acc = {fri_acc:.2f}%")
    print(f"     - Midweek (อังคาร - พฤหัสบดี)         : {int(mid_mask.sum()):2d} วัน | MAE = {mid_mae:.2f} บ. | Dir Acc = {mid_acc:.2f}%")

    # 10.3 Month End Window Dressing
    m_end_mask = (report_df['Is_Month_End'] == 1)
    m_end_mae = float(report_df.loc[m_end_mask, 'Abs_Price_Error'].mean()) if m_end_mask.sum() > 0 else 0.0
    norm_m_mae = float(report_df.loc[~m_end_mask, 'Abs_Price_Error'].mean()) if (~m_end_mask).sum() > 0 else 0.0
    print(f"  3. Month-End Institutional Window Dressing (วันที่ >= 25):")
    print(f"     - Month End   : {int(m_end_mask.sum()):2d} วันเทรด | MAE = {m_end_mae:.2f} บ.")
    print(f"     - Normal Days : {int((~m_end_mask).sum()):2d} วันเทรด | MAE = {norm_m_mae:.2f} บ.")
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
            analyze_price_errors_for_ticker(ticker=ticker, oos_df=oos_df)
        else:
            from run import main as run_main
            run_main()
            break


if __name__ == "__main__":
    main()
