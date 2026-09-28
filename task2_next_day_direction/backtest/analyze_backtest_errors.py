"""
task2_next_day_direction/analyze_backtest_errors.py
-------------------------------------------------------------------------
Task 2 (Next-Day): Diagnostic Error Analysis & Financial Break-Even Audit
1. Out-of-Sample Test Evaluation (2025 Nov - 2026 Aug)
2. Daily Error Classification:
   - Sideways Noise (|Return| < 0.3%)
   - Overnight Gap Reversal
   - High Volatility Spillover
   - Dividend Season Anomaly (XD Drop)
3. Quantitative Break-Even Point (BEP) & Commission Audit:
   - Commission 0.157% + VAT 7% = 0.168% (Round-Trip = 0.336%) + Slippage 1 Tick
   - Confidence Filtering: P(Up) >= 0.55 or P(Up) >= 0.60
   - จำลองพอร์ต 100,000 บาท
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

from features.task_features import build_next_day_features, get_feature_columns
from set_market_rules import average_slippage_pct


def classify_direction_error_reason(row) -> str:
    if row['Direction_Correct'] == 1:
        return "ทำนายทิศทางถูกต้อง (Accurate Trend Prediction)"

    reasons = []
    # 1. Sideways Noise
    if abs(row['Actual_Return_%']) < 0.30:
        reasons.append("ราคาวิ่งแคบเกือบเท่าเดิม (Sideways Noise)")

    # 2. Overnight Gap Reversal
    if abs(row['Overnight_Gap']) >= 0.8:
        reasons.append(f"เปิดกระโดดข้ามคืนสวนทาง (Overnight Gap {row['Overnight_Gap']:+.2f}%)")

    # 3. Dividend Season
    if row.get('Is_Dividend_Season', 0) == 1 and abs(row['Actual_Return_%']) >= 1.0:
        reasons.append("แรงกดดันรอบปันผล XD (Dividend Dilution)")

    # 4. Volatility Spillover
    if row.get('Volat_5D', 0) >= 25.0:
        reasons.append("ความผันผวนสูงผิดปกติ (High Volatility Spillover)")

    if not reasons:
        return "ความผันผวนปกติของตลาด (Normal Market Fluctuation)"
    return " | ".join(reasons)


def analyze_next_day_direction_errors_for_ticker(ticker: str, test_csv: str = None, output_dir: str = None, tick_size: float = None, oos_df: pd.DataFrame = None):
    print(f"\n{'='*75}")
    print(f"📊 [NEXT-DAY DIRECTION] DIAGNOSTIC ERROR & BREAK-EVEN AUDIT: [{ticker}]")
    print(f"{'='*75}")

    if output_dir is None:
        output_dir = CURRENT_DIR
    os.makedirs(output_dir, exist_ok=True)

    if tick_size is None:
        tick_size = 0.50 if 'KBANK' in ticker else 1.00

    if oos_df is not None:
        report_df = oos_df.copy()
        total_days = len(report_df)
        y_true = report_df['Actual_Direction'].values if 'Actual_Direction' in report_df.columns else report_df['Y_Direction_Next'].values
        pred_dir = report_df['Pred_Direction'].values
        close_curr = report_df['Close_Current'].values
        y_close_next = report_df['Y_Close_Next'].values
        if 'Direction_Correct' not in report_df.columns:
            report_df['Direction_Correct'] = (y_true == pred_dir).astype(int)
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
        acc = accuracy_score(y_true, pred_dir) * 100
        prec = precision_score(y_true, pred_dir, zero_division=0) * 100
        rec = recall_score(y_true, pred_dir, zero_division=0) * 100
        f1 = f1_score(y_true, pred_dir, zero_division=0) * 100
        print(f" 📂 3-Fold Walk-Forward Continuous OOS: {total_days} Trading Days ({report_df['Date'].iloc[0]} to {report_df['Date'].iloc[-1]})")
    else:
        df_raw = pd.read_csv(test_csv)
        df_test = build_next_day_features(df_raw, tick_size=tick_size)
        total_days = len(df_test)
        print(f" 📂 Out-of-Sample Test Set: {total_days} Trading Days ({df_test['Date'].iloc[0]} to {df_test['Date'].iloc[-1]})")

        models_dir = os.path.join(PROJECT_ROOT, "models")
        model_path = os.path.join(models_dir, f"{ticker}_task2_next_day_direction_model.pkl")

        if not os.path.exists(model_path):
            print(f" ❌ Model artifact not found: {model_path}. Please run run.py first.")
            return

        art = joblib.load(model_path)
        model = art['model']
        scaler = art.get('scaler', None)
        feature_cols = art.get('feature_columns', get_feature_columns(ticker))
        model_name = art.get('winner_model_name', 'Winner')
        print(f" 🤖 Loaded Next-Day Direction Model: {model_name} (from {os.path.basename(model_path)})")

        X_test = df_test[feature_cols]
        y_true = df_test['Y_Direction_Next'].values
        close_curr = df_test['Close_Current'].values
        y_close_next = df_test['Y_Close_Next'].values

        X_test_eval = scaler.transform(X_test.values) if scaler is not None and model_name in ['ANN', 'SVM', 'LogisticRegression'] else X_test

        pred_dir = model.predict(X_test_eval)
        if hasattr(model, 'predict_proba'):
            prob_up = model.predict_proba(X_test_eval)[:, 1]
        else:
            prob_up = pred_dir.astype(float)

        acc = accuracy_score(y_true, pred_dir) * 100
        prec = precision_score(y_true, pred_dir, zero_division=0) * 100
        rec = recall_score(y_true, pred_dir, zero_division=0) * 100
        f1 = f1_score(y_true, pred_dir, zero_division=0) * 100

        report_df = pd.DataFrame({
            'Date': df_test['Date'],
            'Close_Current': np.round(close_curr, 2),
            'Y_Close_Next': np.round(y_close_next, 2),
            'Actual_Return_%': np.round((y_close_next - close_curr) / close_curr * 100, 2),
            'Actual_Direction': y_true,
            'Pred_Direction': pred_dir,
            'Prob_Up': np.round(prob_up, 4),
            'Direction_Correct': (y_true == pred_dir).astype(int),
            'Overnight_Gap': np.round(df_test['Overnight_Gap'], 2),
            'Volat_5D': np.round(df_test['Volat_5D'], 2),
            'RSI_14': np.round(df_test['RSI_14'], 2),
            'Is_Monday': df_test['Is_Monday'],
            'Is_Friday': df_test['Is_Friday'],
            'Is_Dividend_Season': df_test['Is_Dividend_Season'],
            'Is_Month_End': df_test['Is_Month_End']
        })

    report_df['Error_Reason'] = report_df.apply(classify_direction_error_reason, axis=1)

    print(f"\n📊 OVERALL TEST METRICS (NEXT-DAY DIRECTION - ALL {total_days} DAYS / 3-FOLD WFV):")
    print(f"  - Model Architecture  : {model_name}")
    print(f"  - Accuracy            : {acc:.2f}% (Baseline Random Guess: 50.00%)")
    print(f"  - Precision           : {prec:.2f}%")
    print(f"  - Recall              : {rec:.2f}%")
    print(f"  - F1 Score            : {f1:.2f}%")

    wrong_preds = report_df[report_df['Direction_Correct'] == 0]
    print(f"\n🔍 DIAGNOSTIC ERROR BREAKDOWN ({len(wrong_preds)} INCORRECT DAYS / {total_days} DAYS):")
    print(f"  -------------------------------------------------------------------------")
    reason_counts = {}
    for reasons in wrong_preds['Error_Reason']:
        for r in reasons.split(" | "):
            reason_counts[r] = reason_counts.get(r, 0) + 1
    for r_name, cnt in sorted(reason_counts.items(), key=lambda x: x[1], reverse=True):
        pct = cnt / len(report_df) * 100
        print(f"  • {r_name:55s} : {cnt:2d} วัน ({pct:4.1f}% ของวันทั้งหมด)")
    print(f"  -------------------------------------------------------------------------")

    # Financial Break-Even & Trading Simulation with Max Drawdown (MDD)
    initial_capital = 100_000
    comm_pct_roundtrip = 0.157 * 1.07 * 2
    slippage_pct = average_slippage_pct(ticker, report_df['Date'])
    total_friction_pct = comm_pct_roundtrip + slippage_pct
    actual_returns = report_df['Actual_Return_%'].values

    print(f"\n💰 QUANTITATIVE BREAK-EVEN, COMMISSION & MAX DRAWDOWN (MDD) SIMULATION — LONG-ONLY (บัญชีเงินสด SET ไม่อนุญาต Short):")
    print(f"  (Commission: 0.157% + VAT 7% = 0.168% per side | Round-Trip = {comm_pct_roundtrip:.3f}% | Slippage = 1 Tick ตามตาราง SET รายวัน = เฉลี่ย {slippage_pct:.3f}%))")
    print(f"  (Portfolio Capital Assumption = 100,000 THB | Execution: Overnight Hold (Close_t -> Close_t+1))")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")
    print(f"  Confidence Threshold | Trades | Skipped | Win Rate | Net Return (%) | Net PnL (บาท) | Max Drawdown (MDD) | Broker Fees (บ.) | Status")
    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    prob_up = report_df['Prob_Up'].values if 'Prob_Up' in report_df.columns else pred_dir.astype(float)
    thresholds = [0.50, 0.53, 0.55, 0.58, 0.60]
    for th in thresholds:
        long_mask = prob_up >= th
        # Long-Only: บัญชีเงินสด SET ไม่อนุญาต Short จึงเปิดเฉพาะฝั่ง Long
        active_mask = long_mask
        n_trades = int(active_mask.sum())
        skipped = total_days - n_trades

        if n_trades > 0:
            trade_dir = np.zeros(total_days)
            trade_dir[long_mask] = 1.0

            gross_trade_returns = trade_dir * actual_returns
            net_trade_returns = gross_trade_returns - (total_friction_pct * active_mask)

            equity_curve = np.cumprod(1.0 + net_trade_returns / 100.0)
            running_max = np.maximum.accumulate(equity_curve)
            drawdowns = (equity_curve - running_max) / running_max
            max_drawdown_pct = np.min(drawdowns) * 100.0

            net_pnl = initial_capital * (equity_curve[-1] - 1.0)
            net_ret_pct = (equity_curve[-1] - 1.0) * 100.0

            total_fees_paid = n_trades * (total_friction_pct / 100.0) * initial_capital

            sub_act_dir = y_true[active_mask]
            sub_pred_dir = pred_dir[active_mask]
            win_rate = accuracy_score(sub_act_dir, sub_pred_dir) * 100.0

            status = "❌ Broker Wins (High Churn)" if net_pnl <= 0 else "✅ Crushes Break-Even! 🚀"
            label = f"P(Up) >= {th:.2f}" if th > 0.50 else "All Up Signals (P >= 0.50)"

            print(f"  {label:20s} | {n_trades:4d}   | {skipped:4d}    | {win_rate:6.2f}%  | {net_ret_pct:+12.2f}% | {net_pnl:+11,.0f} ฿ | {max_drawdown_pct:16.2f}% | {total_fees_paid:13,.0f} ฿ | {status}")

    print(f"  --------------------------------------------------------------------------------------------------------------------------------------")

    csv_filename = f"error_analysis_{ticker}_next_day.csv"
    csv_path = os.path.join(output_dir, csv_filename)
    report_df.to_csv(csv_path, index=False)
    print(f"\n 💾 Saved daily next-day direction error report to: {csv_path}\n")

    return report_df


def main():
    for ticker in ['ADVANC', 'KBANK']:
        csv_path = os.path.join(CURRENT_DIR, f"error_analysis_{ticker}_next_day.csv")
        if os.path.exists(csv_path):
            oos_df = pd.read_csv(csv_path)
            analyze_next_day_direction_errors_for_ticker(ticker=ticker, oos_df=oos_df)
        else:
            from run import main as run_main
            run_main()
            break


if __name__ == "__main__":
    main()
