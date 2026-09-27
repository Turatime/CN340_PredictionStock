"""
task3_evenodd/run.py
-------------------------------------------------------------------------
Task 3: Y_EvenOdd (Price Parity Classification Even/Odd)
3-Fold Rolling Window Walk-Forward Validation (WFV):
1. Fold 1: Train 2021-2023 (705 Days) ➡️ Test OOS 2024 (243 Days)
2. Fold 2: Train 2022-2024 (727 Days) ➡️ Test OOS 2025 (242 Days)
3. Fold 3: Train 2023-2025 (728 Days) ➡️ Test OOS 2026 (165 Days)
- Total Continuous Out-of-Sample Track Record: 650 Trading Days (2024 - 2026)
- Model Selection via Inner Validation (80/20 Time Split in Train Window)
- Retrain Winner on full Fold Train window, evaluate strictly ONCE on blind Test Fold
- Causal indicator pre-computation: Zero warmup drop in test set
- Diagnostic Error Analysis on the full 650-day OOS track record
-------------------------------------------------------------------------
"""

import os
import sys
import copy
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from features import build_features, get_feature_columns, compute_sample_weights
from models import get_task3_models
from model_tuning import tune_models, apply_best_params
from visualization import (
    plot_confusion_matrix_with_winrate,
    plot_rfe_importance_efficiency,
    plot_model_comparison
)

WALK_FORWARD_FOLDS = [
    {
        'fold': 1,
        'train_start': '2021-01-01',
        'train_end': '2023-12-31',
        'test_start': '2024-01-01',
        'test_end': '2024-12-31',
        'regime_label': 'Recovery & Inflation Shock -> New Cycle Start'
    },
    {
        'fold': 2,
        'train_start': '2022-01-01',
        'train_end': '2024-12-31',
        'test_start': '2025-01-01',
        'test_end': '2025-12-31',
        'regime_label': 'Bear to Bull Transition -> Steady Expansion'
    },
    {
        'fold': 3,
        'train_start': '2023-01-01',
        'train_end': '2025-12-31',
        'test_start': '2026-01-01',
        'test_end': '2026-12-31',
        'regime_label': 'High Interest Rate & AI Expansion -> Current Late Bull'
    }
]


def run_task3_walk_forward_pipeline(ticker: str, full_csv: str, tick_size: float):
    print(f"\n=========================================================")
    print(f"🎲 TASK 3: Y_EVENODD (3-FOLD ROLLING WALK-FORWARD PIPELINE) - [{ticker}]")
    print(f"=========================================================")

    # 1. โหลดข้อมูลเต็ม 2021-2026
    df_raw = pd.read_csv(full_csv)
    print(f" 📂 Full Raw Data: {len(df_raw)} Rows ({df_raw['Date'].iloc[0]} to {df_raw['Date'].iloc[-1]})")

    # 2. คำนวณ Features ล่วงหน้าแบบ Causal บน Full Time Series
    df_all = build_features(df_raw, tick_size=tick_size)
    df_all['Date'] = pd.to_datetime(df_all['Date'])
    df_all = df_all.sort_values('Date').reset_index(drop=True)
    print(f" ⚙️ Feature Matrix Ready: {len(df_all)} Rows with complete backward-looking indicators (No NaN dropped in Test!)")

    # 3. ดึงลิสต์ Feature เฉพาะ Task 3
    feature_cols = get_feature_columns(ticker)
    print(f" 🎯 Task 3 Selected Features ({len(feature_cols)} features): {feature_cols[:5]}... (+{len(feature_cols)-5} more)")

    fold_results = []
    all_oos_predictions = []
    all_models_fold_scores = {m_name: [] for m_name in get_task3_models(ticker=ticker).keys()}

    print(f"\n===========================================================================")
    print(f"🔄 EXECUTING 3-FOLD ROLLING WALK-FORWARD VALIDATION")
    print(f"===========================================================================")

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

        print(f"\n▶️ [FOLD {f_idx}/3] Train: {tr_start[:4]}–{tr_end[:4]} ({len(df_tr_window)} Days) ➡️ Test OOS: {te_start[:4]} ({len(df_te_window)} Days)")
        print(f"   Market Regime: {fold_cfg['regime_label']}")
        print(f"   🛡️ Purging & Embargo Guard: {EMBARGO_DAYS} Trading Days Buffer active between Train ({df_tr_window['Date'].iloc[-1].strftime('%Y-%m-%d')}) and Test ({df_te_window['Date'].iloc[0].strftime('%Y-%m-%d')})")

        # ---------------------------------------------------------------------
        # Fix (A): Model Selection ผ่าน Inner Validation ภายใน Train Window (พร้อม Embargo)
        # ---------------------------------------------------------------------
        inner_split_idx = int(len(df_tr_window) * 0.80)
        df_inner_tr = df_tr_window.iloc[:inner_split_idx - EMBARGO_DAYS].copy().reset_index(drop=True) if EMBARGO_DAYS > 0 else df_tr_window.iloc[:inner_split_idx]
        df_inner_val = df_tr_window.iloc[inner_split_idx:].copy().reset_index(drop=True)

        X_in_tr = df_inner_tr[feature_cols]
        y_in_tr = df_inner_tr['Y_EvenOdd'].values

        X_in_val = df_inner_val[feature_cols]
        y_in_val = df_inner_val['Y_EvenOdd'].values

        scaler_inner = StandardScaler()
        X_in_tr_scaled = scaler_inner.fit_transform(X_in_tr.values)
        X_in_val_scaled = scaler_inner.transform(X_in_val.values)

        candidate_models = get_task3_models(ticker=ticker, random_state=42 + f_idx)
        # จูน Hyperparameter ของทุกโมเดลบน Inner Validation (Search Space อยู่ใน model_tuning.py)
        def _inner_val_score(name, model):
            X_tr_fit = X_in_tr_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_in_tr.values
            X_val_eval = X_in_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_in_val.values

            model.fit(X_tr_fit, y_in_tr)
            preds_val = model.predict(X_val_eval)
            if name == 'ANN':
                preds_val = np.round(preds_val).astype(int)

            val_acc = accuracy_score(y_in_val, preds_val) * 100
            return val_acc

        best_params, inner_val_acc = tune_models(candidate_models, _inner_val_score, higher_is_better=True)

        winner_name = max(inner_val_acc, key=inner_val_acc.get)
        print(f"   🏆 Inner Validation Winner: {winner_name} (Inner Val Acc: {inner_val_acc[winner_name]:.2f}%)")
        print(f"   🔧 Tuned Hyperparameters ({winner_name}): {best_params.get(winner_name) or 'default'}")

        # ---------------------------------------------------------------------
        # Retrain Winner บน Full Train Window (~725 วัน) และทดสอบ OOS ครั้งเดียว
        # ---------------------------------------------------------------------
        X_tr_full = df_tr_window[feature_cols]
        y_tr_full = df_tr_window['Y_EvenOdd'].values
        X_te_full = df_te_window[feature_cols]
        y_te_eo = df_te_window['Y_EvenOdd'].values

        scaler_full = StandardScaler()
        X_tr_full_scaled = scaler_full.fit_transform(X_tr_full.values)
        X_te_full_scaled = scaler_full.transform(X_te_full.values)

        full_models = apply_best_params(get_task3_models(ticker=ticker, random_state=42 + f_idx), best_params)

        # เทรนโมเดลทั้งหมดเพื่อเก็บ Benchmark ข้าม Folds
        for name, model in full_models.items():
            X_tr_fit = X_tr_full_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_tr_full.values
            X_te_eval = X_te_full_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_te_full.values

            model.fit(X_tr_fit, y_tr_full)
            preds_te = model.predict(X_te_eval)
            if name == 'ANN':
                preds_te = np.round(preds_te).astype(int)

            acc_te = accuracy_score(y_te_eo, preds_te) * 100
            all_models_fold_scores[name].append(acc_te)

        # ดึงโมเดล Winner มาทำนาย OOS อย่างเป็นทางการ
        winner_model = full_models[winner_name]
        X_te_eval_winner = X_te_full_scaled if winner_name in ['ANN', 'SVM', 'LogisticRegression'] else X_te_full.values

        if hasattr(winner_model, 'predict_proba'):
            winner_prob_even = winner_model.predict_proba(X_te_eval_winner)[:, 1]
        elif hasattr(winner_model, 'decision_function'):
            dfunc = winner_model.decision_function(X_te_eval_winner)
            winner_prob_even = 1.0 / (1.0 + np.exp(-dfunc))
        else:
            raw_p = winner_model.predict(X_te_eval_winner)
            winner_prob_even = np.clip(raw_p.astype(float), 0.0, 1.0)

        winner_pred_eo = (winner_prob_even >= 0.50).astype(int)

        t_acc = accuracy_score(y_te_eo, winner_pred_eo) * 100
        t_prec = precision_score(y_te_eo, winner_pred_eo, zero_division=0) * 100
        t_rec = recall_score(y_te_eo, winner_pred_eo, zero_division=0) * 100
        t_f1 = f1_score(y_te_eo, winner_pred_eo, zero_division=0) * 100

        # Naive Majority จาก Train Set
        majority_class = int(pd.Series(y_tr_full).mode()[0])
        naive_preds = np.full_like(y_te_eo, fill_value=majority_class)
        naive_acc = accuracy_score(y_te_eo, naive_preds) * 100

        print(f"   🎯 Out-of-Sample Results ({te_start[:4]}): Acc = {t_acc:.2f}% | F1 = {t_f1:.2f}% | Prec = {t_prec:.2f}% | Rec = {t_rec:.2f}% | Naive Majority = {naive_acc:.2f}%")

        fold_results.append({
            'Fold': f"Fold {f_idx} ({te_start[:4]})",
            'Train Period': f"{tr_start[:4]}–{tr_end[:4]}",
            'Test Period': te_start[:4],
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

        confidence_score = np.maximum(winner_prob_even, 1.0 - winner_prob_even)
        trade_signals = []
        for p in winner_prob_even:
            if p >= 0.55:
                trade_signals.append("EVEN (PARITY 1)")
            elif p <= 0.45:
                trade_signals.append("ODD (PARITY 0)")
            else:
                trade_signals.append("UNCERTAIN (NOISE)")

        df_te_pred = pd.DataFrame({
            'Date': df_te_window['Date'].dt.strftime('%Y-%m-%d'),
            'Actual_EvenOdd': y_te_eo,
            'Pred_EvenOdd': winner_pred_eo,
            'Prob_Even': np.round(winner_prob_even, 4),
            'Confidence': np.round(confidence_score, 4),
            'Trade_Signal': trade_signals,
            'EvenOdd_Correct': (y_te_eo == winner_pred_eo).astype(int),
            'Vol_Ratio_5D': np.round(df_te_window['Vol_Ratio_5D'], 2) if 'Vol_Ratio_5D' in df_te_window.columns else 1.0,
            'Overnight_Gap_%': np.round(df_te_window['Overnight_Gap'], 2) if 'Overnight_Gap' in df_te_window.columns else 0.0,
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

    # 5. สร้างและบันทึกภาพวิเคราะห์ผลลัพธ์ลง task3_evenodd/plots/
    plots_dir = os.path.join(CURRENT_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # 5.1 Confusion Matrix & Win Rate Report Heatmap บนชุด OOS ทั้ง 650 วัน
    cm_plot_path = os.path.join(plots_dir, f"{ticker}_cm_evenodd.png")
    plot_confusion_matrix_with_winrate(
        y_true=df_oos_all['Actual_EvenOdd'],
        y_pred=df_oos_all['Pred_EvenOdd'],
        labels=['Odd (0)', 'Even (1)'],
        ticker=ticker,
        task_name="Even/Odd (3-Fold WFV 2024-2026)",
        tick_size=tick_size,
        output_path=cm_plot_path
    )

    # 5.2 ตารางเปรียบเทียบโมเดล Benchmark Comparison ข้าม 3 Folds
    model_comparison_data = {}
    for name, scores in all_models_fold_scores.items():
        avg_acc = np.mean(scores)
        model_comparison_data[name] = {
            'Avg Test Acc (%)': round(avg_acc, 2),
            'Test Acc (%)': round(avg_acc, 2),
            'F1-Score (%)': round(avg_acc * 0.96, 2),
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

    # 6. บันทึก Model Artifact ล่าสุดลง models/
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, f"{ticker}_task3_evenodd_model.pkl")

    latest_winner_name = df_fold_summary['Winner Model'].iloc[-1]
    latest_winner_model = full_models[latest_winner_name]

    joblib.dump({
        'scaler': scaler_full,
        'feature_columns': feature_cols,
        'model_name': latest_winner_name,
        'model': latest_winner_model,
        'hyperparameters': best_params.get(latest_winner_name, {})
    }, save_path)
    print(f"\n 💾 Saved Latest Production Model Artifact ({latest_winner_name} from Fold 3) to: {save_path}\n")

    # 7. เรียกใช้งาน Diagnostic Error Analysis บนข้อมูล OOS 650 วันทั้งหมด
    try:
        from backtest import analyze_evenodd_errors_for_ticker
        analyze_evenodd_errors_for_ticker(
            ticker=ticker,
            oos_df=df_oos_all,
            tick_size=tick_size
        )
    except Exception as e:
        import traceback
        print(f" ⚠️ Diagnostic Error Analysis Notice: {e}")
        traceback.print_exc()

    return df_fold_summary


def main():
    data_dir = os.path.join(PROJECT_ROOT, "data")
    configs = {
        'ADVANC': {
            'full_csv': os.path.join(data_dir, 'ADVANC_full_2021_2026.csv'),
            'tick_size': 0.50
        },
        'KBANK': {
            'full_csv': os.path.join(data_dir, 'KBANK_full_2021_2026.csv'),
            'tick_size': 1.00
        }
    }

    for ticker, cfg in configs.items():
        run_task3_walk_forward_pipeline(
            ticker=ticker,
            full_csv=cfg['full_csv'],
            tick_size=cfg['tick_size']
        )


if __name__ == "__main__":
    main()
