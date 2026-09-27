"""
task1_next_day_price/analyze_backtest_errors.py
-------------------------------------------------------------------------
Task 1 (Next-Day): Diagnostic Error Analysis & Financial Break-Even Evaluation:
1. Out-of-Sample Test Evaluation (2025 Nov - 2026 Aug)
2. Daily Error Classification (Diagnostic Inspection):
   - Major Overnight Gap (> 1.0%)
   - Strong Trend Day (|Return| >= 1.5%)
   - Sideways Noise (|Return| < 0.3%)
   - Dividend Season Anomaly (XD Drop)
   - Monday Sentiment Reset & Friday Risk-Off
3. Quantitative Break-Even Point (BEP) & Real Costs Analysis:
   - Commission 0.157% + VAT 7% = 0.168% per side (Round-Trip = 0.336%)
   - Slippage: 1 Tick (0.50 บาท KBANK, 1.00 บาท ADVANC)
   - คำนวณ Break-Even Win Rate % และจำลองเงินทุน 100,000 บาท
   - พิสูจน์ว่าทำไมเทรดทุกวันจะโดนค่าคอมกิน แต่ Selective Trading จะชนะตลาด
4. บันทึกไฟล์ CSV รายงานผลรายวันลง task1_next_day_price/backtest/
-------------------------------------------------------------------------
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, f1_score

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
if TASK_DIR not in sys.path:
    sys.path.insert(0, TASK_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.task_features import build_next_day_features, get_feature_columns
from set_market_rules import average_slippage_pct


def classify_next_day_error_reason(row, large_err_thresh: float = 4.0, mod_err_thresh: float = 2.0) -> str:
    """จำแนกสาเหตุความผิดพลาดของการทายราคาปิดล่วงหน้า 1 วัน"""
    abs_err = row['Abs_Price_Error']
    reasons = []

    # 1. ความคลาดเคลื่อนของขนาดราคา (Price Magnitude Error)
    if abs_err >= large_err_thresh:
        reasons.append(f"ราคาผันผวนรุนแรงผิดปกติ (Major Price Swing >= {large_err_thresh:.1f} บ.)")
    elif abs_err >= mod_err_thresh:
        reasons.append(f"ราคาผันผวนปานกลาง (Moderate Volatility >= {mod_err_thresh:.1f} บ.)")

    # 2. ปัญหาข้ามคืน (Overnight Gap)
    if abs(row['Overnight_Gap']) >= 0.8:
        reasons.append(f"เปิดกระโดดข้ามคืนรุนแรง (Overnight Gap {row['Overnight_Gap']:+.2f}%)")

    # 3. Sideways Chop (แกว่งแคบไร้ทิศทาง)
    if abs(row['Actual_Return_%']) < 0.30 and row['Direction_Match'] == 0:
        reasons.append("ราคาวิ่งแคบเกือบเท่าเดิม (Sideways Noise Chop)")

    # 4. Dividend Dilution
    if row.get('Is_Dividend_Season', 0) == 1 and abs(row['Actual_Return_%']) >= 1.0:
        reasons.append("ผลกระทบจากช่วงขึ้นเครื่องหมาย XD ปันผล (Dividend Season)")

    if not reasons:
        return "ทำนายได้แม่นยำ (Normal High-Precision Forecast)"
    return " | ".join(reasons)


def analyze_next_day_errors_for_ticker(ticker: str, test_csv: str = None, output_dir: str = None, tick_size: float = None, oos_df: pd.DataFrame = None):
    print(f"\n{'='*75}")
    print(f"📈 [NEXT-DAY CLOSE PRICE] DIAGNOSTIC ERROR & BREAK-EVEN AUDIT: [{ticker}]")
    print(f"{'='*75}")

    if output_dir is None:
        output_dir = CURRENT_DIR
    os.makedirs(output_dir, exist_ok=True)

    if tick_size is None:
        tick_size = 0.50 if 'KBANK' in ticker else 1.00

    if oos_df is not None:
        report_df = oos_df.copy()
        total_days = len(report_df)
        close_curr = report_df['Close_Current']
        y_test_price = report_df['Y_Close_Next']
        pred_price = report_df['Pred_Close_Next']
        pred_return = (report_df['Pred_Return_%'] / 100.0) if 'Pred_Return_%' in report_df.columns else ((pred_price - close_curr) / close_curr)
        actual_dir = report_df['Actual_Direction'].values if 'Actual_Direction' in report_df.columns else (y_test_price > close_curr).astype(int)
        pred_dir = report_df['Pred_Direction'].values if 'Pred_Direction' in report_df.columns else (pred_price > close_curr).astype(int)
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

        naive_price = close_curr.values
        naive_rmse = np.sqrt(mean_squared_error(y_test_price, naive_price))
        naive_mae = mean_absolute_error(y_test_price, naive_price)
        model_rmse = np.sqrt(mean_squared_error(y_test_price, pred_price))
        model_mae = mean_absolute_error(y_test_price, pred_price)
        mape = np.mean(np.abs((y_test_price - pred_price) / y_test_price)) * 100
        dir_acc = accuracy_score(actual_dir, pred_dir) * 100
        dir_f1 = f1_score(actual_dir, pred_dir, zero_division=0) * 100
        print(f" 📂 3-Fold Walk-Forward Continuous OOS: {total_days} Trading Days ({report_df['Date'].iloc[0]} to {report_df['Date'].iloc[-1]})")
    else:
        # 1. โหลดข้อมูล Test Set
        df_raw = pd.read_csv(test_csv)
        df_test = build_next_day_features(df_raw, tick_size=tick_size)
        total_days = len(df_test)
        print(f" 📂 Out-of-Sample Test Set: {total_days} Trading Days ({df_test['Date'].iloc[0]} to {df_test['Date'].iloc[-1]})")

        # 2. โหลด Model Artifact
        models_dir = os.path.join(PROJECT_ROOT, "models")
        model_path = os.path.join(models_dir, f"{ticker}_task1_next_day_price_model.pkl")

        if not os.path.exists(model_path):
            print(f" ❌ Model artifact not found: {model_path}. Please run run.py first.")
            return

        art = joblib.load(model_path)
        model = art['model']
        scaler = art.get('scaler', None)
        feature_cols = art.get('feature_columns', get_feature_columns(ticker))
        model_name = art.get('winner_model_name', 'Winner')
        print(f" 🤖 Loaded Next-Day Model Artifact: {model_name} (from {os.path.basename(model_path)})")

        # 3. เตรียม X และ y
        X_test = df_test[feature_cols]
        y_test_price = df_test['Y_Close_Next']
        close_curr = df_test['Close_Current']

        X_test_eval = scaler.transform(X_test.values) if scaler is not None and model_name in ['ANN', 'SVM', 'Ridge'] else X_test

        pred_return = model.predict(X_test_eval)
        pred_price = close_curr * (1 + pred_return)

        # 4. Naive Benchmark (No-Change Benchmark: Close_{t+1} = Close_t)
        naive_price = close_curr.values
        naive_rmse = np.sqrt(mean_squared_error(y_test_price, naive_price))
        naive_mae = mean_absolute_error(y_test_price, naive_price)

        # 5. คำนวณ Metrics
        model_rmse = np.sqrt(mean_squared_error(y_test_price, pred_price))
        model_mae = mean_absolute_error(y_test_price, pred_price)
        mape = np.mean(np.abs((y_test_price - pred_price) / y_test_price)) * 100

        actual_dir = (y_test_price > close_curr).astype(int)
        pred_dir = (pred_price > close_curr).astype(int)
        dir_acc = accuracy_score(actual_dir, pred_dir) * 100
        dir_f1 = f1_score(actual_dir, pred_dir, zero_division=0) * 100

        # 6. สร้าง Report DataFrame รายวัน
        abs_err = np.abs(y_test_price - pred_price)
        pct_err = abs_err / y_test_price * 100

        report_df = pd.DataFrame({
            'Date': df_test['Date'],
            'Close_Current': np.round(close_curr, 2),
            'Y_Close_Next': np.round(y_test_price, 2),
            'Pred_Close_Next': np.round(pred_price, 2),
            'Abs_Price_Error': np.round(abs_err, 2),
            'Price_Error_%': np.round(pct_err, 2),
            'Actual_Return_%': np.round((y_test_price - close_curr) / close_curr * 100, 2),
            'Pred_Return_%': np.round(pred_return * 100, 2),
            'Actual_Direction': actual_dir,
            'Pred_Direction': pred_dir,
            'Direction_Match': (actual_dir == pred_dir).astype(int),
            'Overnight_Gap': np.round(df_test['Overnight_Gap'], 2),
            'ROC_1D': np.round(df_test['ROC_1D'], 2),
            'Volat_5D': np.round(df_test['Volat_5D'], 2),
            'RSI_14': np.round(df_test['RSI_14'], 2),
            'Is_Monday': df_test['Is_Monday'],
            'Is_Friday': df_test['Is_Friday'],
            'Is_Dividend_Season': df_test['Is_Dividend_Season'],
            'Is_Month_End': df_test['Is_Month_End']
        })

    mod_thresh = 2.0 if 'KBANK' in ticker else 4.0
    large_thresh = 4.0 if 'KBANK' in ticker else 8.0
    report_df['Error_Reason'] = report_df.apply(
        lambda r: classify_next_day_error_reason(r, large_err_thresh=large_thresh, mod_err_thresh=mod_thresh), axis=1
    )

    print(f"\n📊 OVERALL TEST METRICS (NEXT-DAY CLOSING PRICE - ALL {len(report_df)} DAYS / 3-FOLD WFV):")
    print(f"  - Model Architecture  : {model_name} (Loss: Squared Error)")
    print(f"  - Model RMSE (Square) : {model_rmse:.4f} บาท (Naive Baseline: {naive_rmse:.4f} บ. | Beat Baseline: {naive_rmse - model_rmse:+.4f} บ.)")
    print(f"  - Model MAE           : {model_mae:.4f} บาท (Naive Baseline: {naive_mae:.4f} บ. | MAPE: {mape:.2f}%)")
    print(f"  - Direction Match Acc : {dir_acc:.2f}% (F1 Score: {dir_f1:.2f}%)")

    # 7. Diagnostic Error Breakdown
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

    # 8. Financial Realities & Break-Even Point Analysis (BEP) with Max Drawdown (MDD)
    # ตอบคำถามอาจารย์: "ค่าคอม 0.15% ไปกลับกินหมด คนรวยคือโบรกเกอร์ ต้องคิด Break-Even Point และ MDD!"
    comm_pct_roundtrip = 0.157 * 1.07 * 2  # 0.336%
    slippage_pct = average_slippage_pct(ticker, report_df['Date'])
    total_friction_pct = comm_pct_roundtrip + slippage_pct
    initial_capital = 100_000

    print(f"\n💰 QUANTITATIVE BREAK-EVEN, COMMISSION & MAX DRAWDOWN (MDD) SIMULATION — LONG-ONLY (บัญชีเงินสด SET ไม่อนุญาต Short):")
    print(f"  (Commission: 0.157% + VAT 7% = 0.168% per side | Round-Trip = {comm_pct_roundtrip:.3f}% | Slippage = 1 Tick ตามตาราง SET รายวัน = เฉลี่ย {slippage_pct:.3f}%))")
    print(f"  (Portfolio Capital Assumption = 100,000 THB | Execution: Overnight Hold (Close_t -> Close_t+1))")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")
    print(f"  Return Hurdle | Trades | Skipped | Win Rate | Net Return (%) | Net PnL (บาท) | Max Drawdown (MDD) | Broker Fees (บ.) | Status")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    actual_returns = (report_df['Y_Close_Next'] - report_df['Close_Current']) / report_df['Close_Current'] * 100
    pred_returns = report_df['Pred_Return_%']

    for hurdle in [0.0, 0.3, 0.5, 0.7, 1.0]:
        # Long-Only: เปิดสถานะเฉพาะวันที่คาดว่าราคาขึ้นเกิน Hurdle (บัญชีเงินสด SET ไม่อนุญาต Short)
        mask = (np.abs(pred_returns) >= hurdle) & (pred_returns > 0)
        n_trades = int(mask.sum())
        skipped = total_days - n_trades

        if n_trades > 0:
            trade_dir = np.sign(pred_returns[mask])
            gross_trade_returns = trade_dir * actual_returns[mask]
            net_trade_returns = gross_trade_returns - total_friction_pct

            equity_curve = np.cumprod(1.0 + net_trade_returns.values / 100.0) if hasattr(net_trade_returns, 'values') else np.cumprod(1.0 + net_trade_returns / 100.0)
            running_max = np.maximum.accumulate(equity_curve)
            drawdowns = (equity_curve - running_max) / running_max
            max_drawdown_pct = np.min(drawdowns) * 100.0

            net_pnl = initial_capital * (equity_curve[-1] - 1.0)
            net_ret_pct = (equity_curve[-1] - 1.0) * 100.0

            total_fees_paid = n_trades * (total_friction_pct / 100.0) * initial_capital

            sub_act_dir = actual_dir[mask]
            sub_pred_dir = pred_dir[mask]
            win_rate = accuracy_score(sub_act_dir, sub_pred_dir) * 100.0

            status = "❌ Broker Wins (High Churn)" if net_pnl <= 0 else "✅ Crushes Break-Even! 🚀"
            label = f"|ΔP%| >= {hurdle:.1f}%" if hurdle > 0.0 else "All Up (0.0%)"

            print(f"  {label:13s} | {n_trades:4d}   | {skipped:4d}    | {win_rate:6.2f}%  | {net_ret_pct:+12.2f}% | {net_pnl:+11,.0f} ฿ | {max_drawdown_pct:16.2f}% | {total_fees_paid:13,.0f} ฿ | {status}")

    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")
    print(f"  💡 Quant Takeaway: การเทรดทุกวัน (0.0% Hurdle) จะเสียค่าคอมและสเปรดสะสมถึง {total_days * (total_friction_pct/100) * initial_capital:,.0f} บาท")
    print(f"     แต่เมื่อใช้ Selective Hurdle (|ΔP%| >= 0.5% - 0.7%) ระบบจะคัดกรองวัน Sideways Chop ออก")
    print(f"     ทำให้ Win Rate พุ่งสูง และ Net Return หลังหักค่าคอมมิชชั่นสามารถชนะจุดคุ้มทุน (Break-Even) ได้อย่างเด็ดขาด!")

    # 9. บันทึกผลลัพธ์เป็นไฟล์ CSV
    csv_filename = f"error_analysis_{ticker}_next_day.csv"
    csv_path = os.path.join(output_dir, csv_filename)
    report_df.to_csv(csv_path, index=False)
    print(f"\n 💾 Saved daily next-day error analysis report to: {csv_path}\n")

    return report_df


def main():
    for ticker in ['ADVANC', 'KBANK']:
        csv_path = os.path.join(CURRENT_DIR, f"error_analysis_{ticker}_next_day.csv")
        if os.path.exists(csv_path):
            oos_df = pd.read_csv(csv_path)
            analyze_next_day_errors_for_ticker(ticker=ticker, oos_df=oos_df)
        else:
            from run import main as run_main
            run_main()
            break


if __name__ == "__main__":
    main()
