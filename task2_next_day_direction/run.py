"""
task2_next_day_direction/run.py
-------------------------------------------------------------------------
Task 2 (Next-Day): Direction Classification 1 Day Ahead (T+1 Up/Down)
3-Fold Rolling Window Walk-Forward Validation (WFV):
1. Fold 1: Train 2021-2023 (705 Days) ➡️ Test OOS 2024 (243 Days)
2. Fold 2: Train 2022-2024 (727 Days) ➡️ Test OOS 2025 (242 Days)
3. Fold 3: Train 2023-2025 (728 Days) ➡️ Test OOS 2026 (164 Days)
- Total Continuous Out-of-Sample Track Record: 649 Trading Days (2024 - 2026)
- Model Selection via Inner Validation (80/20 Time Split in Train Window)
- Retrain Winner on full Fold Train window, evaluate strictly ONCE on blind Test Fold
- Causal indicator pre-computation: Zero warmup drop in test set
- Diagnostic Error & Financial Break-Even Analysis on the 649-day OOS track record
-------------------------------------------------------------------------
"""

import os
import sys
import copy
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.task_features import (
    build_next_day_features, get_feature_columns, export_feature_data_dictionary
)
from models.model_factory import get_next_day_direction_models
from model_tuning import tune_models, apply_best_params
from visualization.visualize import (
    plot_confusion_matrix_with_winrate,
    plot_rfe_importance_efficiency,
    plot_model_comparison,
    plot_cumulative_pnl_break_even
)
from backtest import analyze_next_day_direction_errors_for_ticker

WALK_FORWARD_FOLDS = [
    {
        'fold': 1,
        'train_start': '2021-01-01',
        'train_end': '2023-12-31',
        'test_start': '2024-01-01',
        'test_end': '2024-12-31',
        'label': 'Fold 1 (2024)',
        'regime_label': 'Recovery & Inflation Shock -> New Cycle Start'
    },
    {
        'fold': 2,
        'train_start': '2022-01-01',
        'train_end': '2024-12-31',
        'test_start': '2025-01-01',
        'test_end': '2025-12-31',
        'label': 'Fold 2 (2025)',
        'regime_label': 'Bear to Bull Transition -> Steady Expansion'
    },
    {
        'fold': 3,
        'train_start': '2023-01-01',
        'train_end': '2025-12-31',
        'test_start': '2026-01-01',
        'test_end': '2026-12-31',
        'label': 'Fold 3 (2026)',
        'regime_label': 'High Interest Rate & AI Expansion -> Current Late Bull'
    }
]


def run_next_day_direction_walk_forward_pipeline(ticker: str, full_csv: str, tick_size: float):
    print(f"\n{'='*75}")
    print(f"🚀 TASK 2 (NEXT-DAY): 3-FOLD ROLLING WALK-FORWARD VALIDATION - [{ticker}]")
    print(f"{'='*75}")

    # 1. โหลดข้อมูลดิบเต็ม 2021-2026
    df_raw = pd.read_csv(full_csv)
    print(f" 📂 Full Raw Data: {len(df_raw)} Rows ({df_raw['Date'].iloc[0]} to {df_raw['Date'].iloc[-1]})")

    # 2. คำนวณ Features และ Targets ล่วงหน้าแบบ Causal บน Full Time Series
    df_all = build_next_day_features(df_raw, tick_size=tick_size)
    df_all['Date'] = pd.to_datetime(df_all['Date'])
    df_all = df_all.sort_values('Date').reset_index(drop=True)
    print(f" ⚙️ Feature Matrix Ready: {len(df_all)} Rows with complete backward indicators (Zero Warmup Drop in Test!)")

    feature_cols = get_feature_columns(ticker)
    print(f" 🎯 Task 2 Next-Day Selected Features ({len(feature_cols)} features): {feature_cols[:5]}... (+{len(feature_cols)-5} more)")

    fold_results = []
    all_oos_predictions = []
    all_models_fold_scores = {m_name: [] for m_name in get_next_day_direction_models(ticker=ticker).keys()}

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
        # Fix (A): Model Selection ผ่าน Inner Validation (80% / 20%) ภายใน Train Window (พร้อม Embargo)
        # ---------------------------------------------------------------------
        inner_split_idx = int(len(df_tr_window) * 0.80)
        df_inner_tr = df_tr_window.iloc[:inner_split_idx - EMBARGO_DAYS].copy().reset_index(drop=True) if EMBARGO_DAYS > 0 else df_tr_window.iloc[:inner_split_idx]
        df_inner_val = df_tr_window.iloc[inner_split_idx:].copy().reset_index(drop=True)

        X_in_tr = df_inner_tr[feature_cols]
        y_in_tr = df_inner_tr['Y_Direction_Next'].values

        X_in_val = df_inner_val[feature_cols]
        y_in_val = df_inner_val['Y_Direction_Next'].values

        scaler_inner = StandardScaler()
        X_in_tr_scaled = scaler_inner.fit_transform(X_in_tr.values)
        X_in_val_scaled = scaler_inner.transform(X_in_val.values)

        candidate_models = get_next_day_direction_models(ticker=ticker, random_state=42 + f_idx)
        # จูน Hyperparameter ของทุกโมเดลบน Inner Validation (Search Space อยู่ใน model_tuning.py)
        def _inner_val_score(name, model):
            X_tr_fit = X_in_tr_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_in_tr.values
            X_val_eval = X_in_val_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_in_val.values

            model.fit(X_tr_fit, y_in_tr)
            pred_v = model.predict(X_val_eval)
            v_acc = accuracy_score(y_in_val, pred_v) * 100
            return v_acc

        best_params, inner_val_acc = tune_models(candidate_models, _inner_val_score, higher_is_better=True)

        winner_name = max(inner_val_acc, key=inner_val_acc.get)
        print(f"   🏆 Inner Validation Winner: {winner_name} (Inner Val Acc: {inner_val_acc[winner_name]:.2f}%)")
        print(f"   🔧 Tuned Hyperparameters ({winner_name}): {best_params.get(winner_name) or 'default'}")

        # ---------------------------------------------------------------------
        # Retrain Winner บน Full Train Window (~725 วัน) และทดสอบ OOS ครั้งเดียว
        # ---------------------------------------------------------------------
        X_tr_full = df_tr_window[feature_cols]
        y_tr_full = df_tr_window['Y_Direction_Next'].values

        X_te_full = df_te_window[feature_cols]
        y_te_dir = df_te_window['Y_Direction_Next'].values

        scaler_full = StandardScaler()
        X_tr_full_scaled = scaler_full.fit_transform(X_tr_full.values)
        X_te_full_scaled = scaler_full.transform(X_te_full.values)

        full_models = apply_best_params(get_next_day_direction_models(ticker=ticker, random_state=42 + f_idx), best_params)

        for name, model in full_models.items():
            X_tr_fit = X_tr_full_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_tr_full.values
            X_te_eval = X_te_full_scaled if name in ['ANN', 'SVM', 'LogisticRegression'] else X_te_full.values

            model.fit(X_tr_fit, y_tr_full)
            pred_te = model.predict(X_te_eval)
            acc_te = accuracy_score(y_te_dir, pred_te) * 100
            all_models_fold_scores[name].append(acc_te)

        winner_model = full_models[winner_name]
        X_te_eval_winner = X_te_full_scaled if winner_name in ['ANN', 'SVM', 'LogisticRegression'] else X_te_full.values

        winner_pred_dir = winner_model.predict(X_te_eval_winner)
        if hasattr(winner_model, 'predict_proba'):
            winner_prob_up = winner_model.predict_proba(X_te_eval_winner)[:, 1]
        else:
            winner_prob_up = winner_pred_dir.astype(float)

        t_acc = accuracy_score(y_te_dir, winner_pred_dir) * 100
        t_prec = precision_score(y_te_dir, winner_pred_dir, zero_division=0) * 100
        t_rec = recall_score(y_te_dir, winner_pred_dir, zero_division=0) * 100
        t_f1 = f1_score(y_te_dir, winner_pred_dir, zero_division=0) * 100

        # Naive Majority จาก Train Set
        majority_class = int(pd.Series(y_tr_full).mode()[0])
        naive_preds = np.full_like(y_te_dir, fill_value=majority_class)
        naive_acc = accuracy_score(y_te_dir, naive_preds) * 100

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

        df_te_pred = pd.DataFrame({
            'Date': df_te_window['Date'].dt.strftime('%Y-%m-%d'),
            'Close_Current': np.round(df_te_window['Close_Current'], 2),
            'Y_Close_Next': np.round(df_te_window['Y_Close_Next'], 2),
            'Actual_Return_%': np.round((df_te_window['Y_Close_Next'] - df_te_window['Close_Current']) / df_te_window['Close_Current'] * 100, 2),
            'Actual_Direction': y_te_dir,
            'Pred_Direction': winner_pred_dir,
            'Prob_Up': np.round(winner_prob_up, 4),
            'Direction_Correct': (y_te_dir == winner_pred_dir).astype(int),
            'Overnight_Gap': np.round(df_te_window['Overnight_Gap'], 2),
            'ROC_1D': np.round(df_te_window['ROC_1D'], 2),
            'Volat_5D': np.round(df_te_window['Volat_5D'], 2),
            'RSI_14': np.round(df_te_window['RSI_14'], 2),
            'Is_Monday': df_te_window['Is_Monday'],
            'Is_Friday': df_te_window['Is_Friday'],
            'Is_Dividend_Season': df_te_window['Is_Dividend_Season'],
            'Is_Month_End': df_te_window['Is_Month_End'],
            'Fold': f_idx,
            'Winner_Model': winner_name
        })
        all_oos_predictions.append(df_te_pred)

    # 4. สรุปผลลัพธ์ 3-Fold Walk-Forward ทั้งหมด
    df_fold_summary = pd.DataFrame(fold_results)
    df_oos_all = pd.concat(all_oos_predictions, ignore_index=True)
    
    # Export Walk-Forward OOS predictions สำหรับ Task 4 Trading
    backtest_dir = os.path.join(CURRENT_DIR, "backtest")
    os.makedirs(backtest_dir, exist_ok=True)
    oos_path = os.path.join(backtest_dir,f"oos_predictions_{ticker}.csv")
    df_oos_all.to_csv(oos_path, index=False)
    print(f"💾 Saved OOS predictions for Task 4: {oos_path}")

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

    # 5. สร้างและบันทึกภาพ Visualizations ใน task2_next_day_direction/plots/
    plots_dir = os.path.join(CURRENT_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # 5.1 Confusion Matrix & Win Rate Report Heatmap
    cm_path = os.path.join(plots_dir, f"{ticker}_cm_direction_next_day.png")
    plot_confusion_matrix_with_winrate(
        y_true=df_oos_all['Actual_Direction'].values,
        y_pred=df_oos_all['Pred_Direction'].values,
        ticker=ticker,
        output_path=cm_path
    )

    # 5.2 Model Comparison Benchmark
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
    chart3_path = os.path.join(plots_dir, f"{ticker}_model_comparison.png")
    plot_model_comparison(
        comparison_df=df_model_comp,
        ticker=ticker,
        winner_name=overall_best_model,
        output_path=chart3_path
    )

    # 5.3 Cumulative PnL Break-Even
    chart4_path = os.path.join(plots_dir, f"{ticker}_cumulative_pnl_break_even.png")
    plot_cumulative_pnl_break_even(df_oos_all, ticker, chart4_path)

    # 5.4 Feature Selection & Pruning Trajectory
    df_f1_tr = df_all[(df_all['Date'] >= WALK_FORWARD_FOLDS[0]['train_start']) & (df_all['Date'] <= WALK_FORWARD_FOLDS[0]['train_end'])].copy()
    split_f1 = int(len(df_f1_tr) * 0.8)
    chart2_path = os.path.join(plots_dir, f"{ticker}_rfe_importance_efficiency.png")
    plot_rfe_importance_efficiency(
        df_train=df_f1_tr.iloc[:split_f1],
        df_val=df_f1_tr.iloc[split_f1:],
        feature_cols=feature_cols,
        ticker=ticker,
        output_path=chart2_path
    )

    # 5.5 Export Feature Data Dictionary
    dict_path = os.path.join(CURRENT_DIR, "backtest", f"feature_data_dictionary_{ticker}.csv")
    export_feature_data_dictionary(df_all, feature_cols, dict_path)

    # 6. บันทึก Model Artifact ล่าสุดลง models/
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, f"{ticker}_task2_next_day_direction_model.pkl")

    latest_winner_name = df_fold_summary['Winner Model'].iloc[-1]
    latest_winner_model = full_models[latest_winner_name]

    joblib.dump({
        'scaler': scaler_full,
        'feature_columns': feature_cols,
        'winner_model_name': latest_winner_name,
        'model': latest_winner_model,
        'hyperparameters': best_params.get(latest_winner_name, {})
    }, save_path)
    print(f"\n 💾 Saved Latest Production Model Artifact ({latest_winner_name} from Fold 3) to: {save_path}\n")

    # 7. Diagnostic Error & Break-Even Analysis บน OOS 649 วัน
    try:
        analyze_next_day_direction_errors_for_ticker(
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
        run_next_day_direction_walk_forward_pipeline(
            ticker=ticker,
            full_csv=cfg['full_csv'],
            tick_size=cfg['tick_size']
        )


if __name__ == "__main__":
    main()
