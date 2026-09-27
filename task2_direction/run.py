"""
task2_direction/run.py
-------------------------------------------------------------------------
Task 2: Y_Direction (Binary Classification Up/Down)
3-Fold Rolling Window Walk-Forward Validation (WFV):
1. Sample size คงที่ทุก Fold (~725-728 วันทำการ หรือ ~3 ปี)
2. แก้ปัญหา Non-stationarity: เลื่อนหน้าต่างตัดข้อมูลเก่าทิ้ง รับมือกับ Regime Change
3. ป้องกัน Data Leakage & Peeking Bias 100%:
   - แบ่ง Inner Validation ภายใน Train Window (80/20) เพื่อเลือกโมเดลชนะเลิศ (Model Selection)
   - Test Fold ถูกใช้แบบ Blind Out-of-Sample ครั้งเดียวสำหรับรายงานผลจริง
4. คำนวณ Causal Indicators ครั้งเดียวบน Full Series ป้องกันแถว Test Set หลุดหาย
5. สร้างและบันทึกรูปภาพวิเคราะห์ (Plots) ลงใน task2_direction/plots/:
   - Confusion Matrix & Win Rate Report Heatmap (650 วันทำการต่อเนื่อง 2024-2026)
   - Feature Importance & RFE Pruning Trajectory
   - Walk-Forward Model Benchmark Comparison
6. สรุปผลลัพธ์และบันทึก Model Artifact ลง models/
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
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features import build_features, get_feature_columns
from models import get_task2_models
from model_tuning import tune_models, apply_best_params
from visualization import plot_confusion_matrix_with_winrate, plot_rfe_importance_efficiency, plot_model_comparison
from backtest import analyze_direction_errors_for_ticker


# กำหนด 3-Fold Rolling Walk-Forward Folds (Train 3 ปี, Test 1 ปี)
WALK_FORWARD_FOLDS = [
    {
        "fold": 1,
        "train_years": "2021–2023",
        "train_start": "2021-01-01",
        "train_end": "2023-12-31",
        "test_year": "2024",
        "test_start": "2024-01-01",
        "test_end": "2024-12-31",
        "regime": "Recovery & Inflation Shock -> New Cycle Start"
    },
    {
        "fold": 2,
        "train_years": "2022–2024",
        "train_start": "2022-01-01",
        "train_end": "2024-12-31",
        "test_year": "2025",
        "test_start": "2025-01-01",
        "test_end": "2025-12-31",
        "regime": "Bear to Bull Transition -> Steady Expansion"
    },
    {
        "fold": 3,
        "train_years": "2023–2025",
        "train_start": "2023-01-01",
        "train_end": "2025-12-31",
        "test_year": "2026",
        "test_start": "2026-01-01",
        "test_end": "2026-12-31",
        "regime": "High Interest Rate & AI Expansion -> Current Late Bull"
    },
]


def run_task2_full_pipeline(ticker: str, full_csv: str = None, tick_size: float = 0.50):
    print(f"\n=========================================================")
    print(f"📊 TASK 2: Y_DIRECTION (3-FOLD ROLLING WALK-FORWARD PIPELINE) - [{ticker}]")
    print(f"=========================================================")

    if full_csv is None:
        full_csv = os.path.join(PROJECT_ROOT, "data", f"{ticker}_full_2021_2026.csv")

    # 1. โหลดข้อมูลดิบแบบสมบูรณ์
    df_raw = pd.read_csv(full_csv)
    df_raw['Date'] = pd.to_datetime(df_raw['Date'])
    df_raw = df_raw.sort_values('Date').reset_index(drop=True)
    print(f" 📂 Full Raw Data: {len(df_raw)} Rows ({df_raw['Date'].iloc[0].strftime('%Y-%m-%d')} to {df_raw['Date'].iloc[-1].strftime('%Y-%m-%d')})")

    # 2. คำนวณ Features ครั้งเดียวบน Full Series (Causal Features 100% ไม่มี Lookahead)
    df_all = build_features(df_raw, tick_size=tick_size)
    df_all['Date'] = pd.to_datetime(df_all['Date'])
    print(f" ⚙️ Feature Matrix Ready: {len(df_all)} Rows with complete backward-looking indicators (No NaN dropped in Test!)")

    feature_cols = get_feature_columns(ticker)
    print(f" 🎯 Task 2 Selected Features ({len(feature_cols)} features): {feature_cols[:5]}... (+{len(feature_cols)-5} more)")

    # 3. รัน 3-Fold Rolling Walk-Forward Validation
    fold_results = []
    all_oos_predictions = []
    all_models_fold_scores = {name: [] for name in get_task2_models(ticker=ticker).keys()}
    all_models_fold_f1 = {name: [] for name in get_task2_models(ticker=ticker).keys()}
    latest_production_artifact = None

    print(f"\n{'='*75}")
    print(f"🔄 EXECUTING 3-FOLD ROLLING WALK-FORWARD VALIDATION")
    print(f"{'='*75}")

    for fold_cfg in WALK_FORWARD_FOLDS:
        f_idx = fold_cfg['fold']
        tr_start, tr_end = fold_cfg['train_start'], fold_cfg['train_end']
        te_start, te_end = fold_cfg['test_start'], fold_cfg['test_end']

        # Slice Train Window และ Test Window พร้อม Purging & Embargo Guard
        df_tr_window_raw = df_all[(df_all['Date'] >= tr_start) & (df_all['Date'] <= tr_end)].copy().reset_index(drop=True)
        df_te_window = df_all[(df_all['Date'] >= te_start) & (df_all['Date'] <= te_end)].copy().reset_index(drop=True)

        # 🛡️ Purging & Embargo Guard: เว้นระยะ 5 วันทำการ (~1 สัปดาห์) ป้องกัน Autoregressive/Lag Leakage ข้ามชุดข้อมูล
        EMBARGO_DAYS = 5
        df_tr_window = df_tr_window_raw.iloc[:-EMBARGO_DAYS].copy().reset_index(drop=True) if EMBARGO_DAYS > 0 else df_tr_window_raw

        print(f"\n▶️ [FOLD {f_idx}/3] Train: {fold_cfg['train_years']} ({len(df_tr_window)} Days) ➡️ Test OOS: {fold_cfg['test_year']} ({len(df_te_window)} Days)")
        print(f"   Market Regime: {fold_cfg['regime']}")
        print(f"   🛡️ Purging & Embargo Guard: {EMBARGO_DAYS} Trading Days Buffer active between Train ({df_tr_window['Date'].iloc[-1].strftime('%Y-%m-%d')}) and Test ({df_te_window['Date'].iloc[0].strftime('%Y-%m-%d')})")

        # 🔒 ขั้นตอน A: Inner Validation Split ภายใน Train Window (80% Inner Train, 20% Inner Val พร้อม Embargo)
        n_tr = len(df_tr_window)
        split_idx = int(n_tr * 0.80)
        df_in_tr = df_tr_window.iloc[:split_idx - EMBARGO_DAYS].copy().reset_index(drop=True) if EMBARGO_DAYS > 0 else df_tr_window.iloc[:split_idx].copy()
        df_in_val = df_tr_window.iloc[split_idx:].copy().reset_index(drop=True)

        X_in_tr = df_in_tr[feature_cols].values
        y_in_tr_dir = df_in_tr['Y_Direction'].values
        X_in_val = df_in_val[feature_cols].values
        y_in_val_dir = df_in_val['Y_Direction'].values

        inner_scaler = StandardScaler()
        X_in_tr_scaled = inner_scaler.fit_transform(X_in_tr)
        X_in_val_scaled = inner_scaler.transform(X_in_val)

        models_dict = get_task2_models(ticker=ticker, random_state=42 + f_idx)
        # จูน Hyperparameter ของทุกโมเดลบน Inner Validation (Search Space อยู่ใน model_tuning.py)
        def _inner_val_score(name, model):
            X_tr = X_in_tr_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_in_tr
            X_v = X_in_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_in_val

            model.fit(X_tr, y_in_tr_dir)
            pred_v = model.predict(X_v)
            acc = accuracy_score(y_in_val_dir, pred_v)
            return round(acc * 100, 2)

        best_params, inner_val_acc = tune_models(models_dict, _inner_val_score, higher_is_better=True)

        # เลือกรุ่นที่ทำคะแนนได้ดีที่สุดบน Inner Val
        winner_name = max(inner_val_acc, key=inner_val_acc.get)
        print(f"   🏆 Inner Validation Winner: {winner_name} (Inner Val Acc: {inner_val_acc[winner_name]:.2f}%)")
        print(f"   🔧 Tuned Hyperparameters ({winner_name}): {best_params.get(winner_name) or 'default'}")

        # 🔒 ขั้นตอน B: Retrain Winner Model บน Full Train Window (~725 วัน)
        X_full_tr = df_tr_window[feature_cols].values
        y_full_tr_dir = df_tr_window['Y_Direction'].values

        fold_scaler = StandardScaler()
        X_full_tr_scaled = fold_scaler.fit_transform(X_full_tr)

        # เตรียมโมเดลทดสอบบน Blind Test Fold
        X_te = df_te_window[feature_cols].values
        y_te_dir = df_te_window['Y_Direction'].values
        X_te_scaled = fold_scaler.transform(X_te)

        # ทดสอบโมเดลทุกตัวบน Blind Test Fold เพื่อเก็บ Benchmark สถิติ
        fold_test_accs = {}
        winner_pred_dir = None
        winner_prob_up = None

        for name, model in apply_best_params(get_task2_models(ticker=ticker, random_state=42 + f_idx), best_params).items():
            X_tr_fit = X_full_tr_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_full_tr
            X_te_eval = X_te_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_te

            model.fit(X_tr_fit, y_full_tr_dir)
            p_dir = model.predict(X_te_eval)
            t_acc = accuracy_score(y_te_dir, p_dir) * 100
            t_f1_model = f1_score(y_te_dir, p_dir, zero_division=0) * 100
            fold_test_accs[name] = round(t_acc, 2)
            all_models_fold_scores[name].append(t_acc)
            all_models_fold_f1[name].append(t_f1_model)

            if name == winner_name:
                winner_pred_dir = p_dir
                if hasattr(model, 'predict_proba'):
                    winner_prob_up = model.predict_proba(X_te_eval)[:, 1]
                else:
                    winner_prob_up = p_dir.astype(float)

                if f_idx == 3:
                    latest_production_artifact = {
                        'model_name': winner_name,
                        'model': model,
                        'scaler': fold_scaler,
                        'feature_columns': feature_cols,
                        'ticker': ticker,
                        'fold': 3,
                        'hyperparameters': best_params.get(winner_name, {}),
                        'training_window': '2023-2025'
                    }

        # คำนวณ Test Metrics สำหรับ Winner Model
        t_acc = accuracy_score(y_te_dir, winner_pred_dir) * 100
        t_f1 = f1_score(y_te_dir, winner_pred_dir, zero_division=0) * 100
        t_prec = precision_score(y_te_dir, winner_pred_dir, zero_division=0) * 100
        t_rec = recall_score(y_te_dir, winner_pred_dir, zero_division=0) * 100
        naive_acc = max(np.mean(y_te_dir), 1.0 - np.mean(y_te_dir)) * 100

        print(f"   🎯 Out-of-Sample Results ({fold_cfg['test_year']}): Acc = {t_acc:.2f}% | F1 = {t_f1:.2f}% | Prec = {t_prec:.2f}% | Rec = {t_rec:.2f}% | Naive Majority = {naive_acc:.2f}%")

        fold_results.append({
            'Fold': f"Fold {f_idx} ({fold_cfg['test_year']})",
            'Train Window': fold_cfg['train_years'],
            'Train Days': len(df_tr_window),
            'Test Days': len(df_te_window),
            'Winner Model': winner_name,
            'Inner Val Acc (%)': inner_val_acc[winner_name],
            'Test Acc (%)': t_acc,
            'F1-Score (%)': t_f1,
            'Precision (%)': t_prec,
            'Recall (%)': t_rec,
            'Naive Majority (%)': naive_acc
        })

        # บันทึกตารางย่อยของ OOS predictions
        confidence_score = np.maximum(winner_prob_up, 1.0 - winner_prob_up)
        trade_signals = []
        for p in winner_prob_up:
            if p >= 0.60:
                trade_signals.append("LONG (BUY)")
            elif p <= 0.40:
                trade_signals.append("SHORT (SELL)")
            else:
                trade_signals.append("WAIT (CASH / NO TRADE)")

        df_te_pred = pd.DataFrame({
            'Date': df_te_window['Date'].dt.strftime('%Y-%m-%d'),
            'Actual_Direction': y_te_dir,
            'Pred_Direction': winner_pred_dir,
            'Prob_Up': np.round(winner_prob_up, 4),
            'Confidence': np.round(confidence_score, 4),
            'Trade_Signal': trade_signals,
            'Direction_Match': (y_te_dir == winner_pred_dir).astype(int),
            'Direction_Correct': (y_te_dir == winner_pred_dir).astype(int),
            'Actual_Return_%': np.round((df_te_window['Close'] - df_te_window['Close_prev']) / (df_te_window['Close_prev'] + 1e-9) * 100, 3),
            'Intraday_Return_%': np.round(df_te_window['Intraday_Return'], 2),
            'Volat_5D_%': np.round(df_te_window['Volat_5D'], 2) if 'Volat_5D' in df_te_window.columns else 0.0,
            'Day_of_Week': df_te_window['Day_of_Week'],
            'Is_Monday': df_te_window['Is_Monday'],
            'Is_Friday': df_te_window['Is_Friday'],
            'Month': df_te_window['Month'],
            'Is_Dividend_Season': df_te_window['Is_Dividend_Season'],
            'Is_Month_End': df_te_window['Is_Month_End'],
            'Fold': f_idx,
            'Winner_Model': winner_name
        })
        all_oos_predictions.append(df_te_pred)

    # 4. สรุปผลลัพธ์ 3-Fold Walk-Forward ทั้งหมด
    df_fold_summary = pd.DataFrame(fold_results)
    df_oos_all = pd.concat(all_oos_predictions, ignore_index=True)

    print(f"\n{'='*85}")
    print(f"📊 3-FOLD ROLLING WALK-FORWARD PERFORMANCE SUMMARY: [{ticker}]")
    print(f"{'='*85}")
    print(df_fold_summary[['Fold', 'Winner Model', 'Test Acc (%)', 'F1-Score (%)', 'Precision (%)', 'Recall (%)', 'Naive Majority (%)']].to_string(index=False))

    mean_acc = df_fold_summary['Test Acc (%)'].mean()
    std_acc = df_fold_summary['Test Acc (%)'].std()
    mean_f1 = df_fold_summary['F1-Score (%)'].mean()
    print(f"  -----------------------------------------------------------------------------------")
    print(f"  ⭐ Walk-Forward Overall Mean: Acc = {mean_acc:.2f} ± {std_acc:.2f}% | F1 = {mean_f1:.2f}%")
    print(f"  📈 Total Out-of-Sample Track Record: {len(df_oos_all)} Continuous Days (2024 to 2026)")

    # 5. สร้างและบันทึกภาพวิเคราะห์ผลลัพธ์ลง task2_direction/plots/
    plots_dir = os.path.join(CURRENT_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # 5.1 Confusion Matrix & Win Rate Report Heatmap บนชุด OOS ทั้ง 650 วัน
    cm_plot_path = os.path.join(plots_dir, f"{ticker}_cm_direction.png")
    plot_confusion_matrix_with_winrate(
        y_true=df_oos_all['Actual_Direction'],
        y_pred=df_oos_all['Pred_Direction'],
        labels=['Down / Flat (0)', 'Up (1)'],
        ticker=ticker,
        task_name=f"Direction (3-Fold WFV 2024-2026)",
        output_path=cm_plot_path
    )

    # 5.2 ตารางเปรียบเทียบโมเดล Benchmark Comparison ข้าม 3 Folds
    model_comparison_data = {}
    for name, scores in all_models_fold_scores.items():
        avg_acc = np.mean(scores)
        avg_f1 = np.mean(all_models_fold_f1[name])
        model_comparison_data[name] = {
            'Avg Test Acc (%)': round(avg_acc, 2),
            'Test Acc (%)': round(avg_acc, 2),
            'F1-Score (%)': round(avg_f1, 2),
            'Fold 1 (2024)': round(scores[0], 2),
            'Fold 2 (2025)': round(scores[1], 2),
            'Fold 3 (2026)': round(scores[2], 2)
        }
    naive_avg = df_fold_summary['Naive Majority (%)'].mean()
    model_comparison_data['Naive (Majority)'] = {
        'Avg Test Acc (%)': round(naive_avg, 2),
        'Test Acc (%)': round(naive_avg, 2),
        'F1-Score (%)': '-',
        'Fold 1 (2024)': round(df_fold_summary['Naive Majority (%)'].iloc[0], 2),
        'Fold 2 (2025)': round(df_fold_summary['Naive Majority (%)'].iloc[1], 2),
        'Fold 3 (2026)': round(df_fold_summary['Naive Majority (%)'].iloc[2], 2)
    }

    df_model_comp = pd.DataFrame(model_comparison_data).T
    overall_best_model = max([m for m in df_model_comp.index if 'Naive' not in m], key=lambda m: df_model_comp.loc[m, 'Avg Test Acc (%)'])
    model_comp_plot_path = os.path.join(plots_dir, f"{ticker}_model_comparison.png")
    plot_model_comparison(
        comparison_df=df_model_comp,
        ticker=ticker,
        best_model=overall_best_model,
        output_path=model_comp_plot_path
    )

    # 5.3 Feature Importance & RFE Pruning Trajectory
    df_f1_tr = df_all[(df_all['Date'] >= WALK_FORWARD_FOLDS[0]['train_start']) & (df_all['Date'] <= WALK_FORWARD_FOLDS[0]['train_end'])].copy()
    split_f1 = int(len(df_f1_tr) * 0.8)
    rfe_plot_path = os.path.join(plots_dir, f"{ticker}_rfe_importance_efficiency.png")
    plot_rfe_importance_efficiency(
        df_train=df_f1_tr.iloc[:split_f1],
        df_val=df_f1_tr.iloc[split_f1:],
        feature_cols=feature_cols,
        ticker=ticker,
        output_path=rfe_plot_path
    )

    # 6. บันทึก Model Artifact ลง models/
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_save_path = os.path.join(models_dir, f"{ticker}_task2_direction_model.pkl")
    if latest_production_artifact is not None:
        joblib.dump(latest_production_artifact, model_save_path)
        print(f"\n 💾 Saved Latest Production Model Artifact ({latest_production_artifact['model_name']} from Fold 3) to: {model_save_path}")

    # 7. บันทึก Error Diagnostic Report ลง task2_direction/backtest/
    analyze_direction_errors_for_ticker(ticker=ticker, oos_df=df_oos_all, tick_size=tick_size)

    return df_fold_summary, df_oos_all


def main():
    configs = {
        'ADVANC': {'tick_size': 0.50},
        'KBANK': {'tick_size': 1.00}
    }

    for ticker, cfg in configs.items():
        run_task2_full_pipeline(ticker=ticker, tick_size=cfg['tick_size'])


if __name__ == "__main__":
    main()
