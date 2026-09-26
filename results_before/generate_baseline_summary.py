import os
import glob
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, log_loss, brier_score_loss, roc_auc_score, mean_absolute_error
)
from scipy.stats import spearmanr

def r2_zero(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred)**2)
    ss_zero = np.sum(y_true**2)
    return 1.0 - (ss_res / ss_zero) if ss_zero > 0 else 0.0

def df_to_markdown_simple(df):
    headers = df.columns.tolist()
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        vals = [str(v) if pd.notna(v) else "" for v in row.values]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)

records = []

# 1. Task 1 Same-day & Next-day
for task_dir, is_next_day in [('task1_price', False), ('task1_next_day_price', True)]:
    for ticker in ['ADVANC', 'KBANK']:
        fname = f"error_analysis_{ticker}_next_day.csv" if is_next_day else f"error_analysis_{ticker}.csv"
        path = os.path.join(task_dir, 'backtest', fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        y_true_ret = df['Actual_Return_%'].values
        y_pred_ret = df['Pred_Return_%'].values
        
        # Years
        df['Year'] = pd.to_datetime(df['Date']).dt.year
        
        # Overall
        mae_ret = mean_absolute_error(y_true_ret, y_pred_ret)
        r2_z = r2_zero(y_true_ret, y_pred_ret)
        dir_acc = accuracy_score(y_true_ret > 0, y_pred_ret > 0) * 100
        ic, _ = spearmanr(y_true_ret, y_pred_ret)
        
        # By Year
        y_metrics = {}
        for yr in [2024, 2025, 2026]:
            sub = df[df['Year'] == yr]
            if len(sub) > 0:
                y_m = mean_absolute_error(sub['Actual_Return_%'], sub['Pred_Return_%'])
                y_r = r2_zero(sub['Actual_Return_%'].values, sub['Pred_Return_%'].values)
                y_da = accuracy_score(sub['Actual_Return_%'] > 0, sub['Pred_Return_%'] > 0) * 100
                y_ic, _ = spearmanr(sub['Actual_Return_%'], sub['Pred_Return_%'])
                y_metrics[yr] = (y_m, y_r, y_da, y_ic)
            else:
                y_metrics[yr] = (np.nan, np.nan, np.nan, np.nan)
                
        records.append({
            'Task': f"{'Next-Day' if is_next_day else 'Same-Day'} Price (Task 1)",
            'Ticker': ticker,
            'Type': 'Regression',
            'Overall Return MAE (%)': round(mae_ret, 3),
            'Overall R2 vs Zero': round(r2_z, 4),
            'Overall Dir Acc (%)': round(dir_acc, 2),
            'Overall Spearman IC': round(ic if not np.isnan(ic) else 0.0, 4),
            '2024 MAE/R2/Acc/IC': f"{y_metrics[2024][0]:.2f}% / {y_metrics[2024][1]:.3f} / {y_metrics[2024][2]:.1f}% / {y_metrics[2024][3]:.3f}",
            '2025 MAE/R2/Acc/IC': f"{y_metrics[2025][0]:.2f}% / {y_metrics[2025][1]:.3f} / {y_metrics[2025][2]:.1f}% / {y_metrics[2025][3]:.3f}",
            '2026 MAE/R2/Acc/IC': f"{y_metrics[2026][0]:.2f}% / {y_metrics[2026][1]:.3f} / {y_metrics[2026][2]:.1f}% / {y_metrics[2026][3]:.3f}"
        })

# 2. Task 2 Direction
for task_dir, is_next_day in [('task2_direction', False), ('task2_next_day_direction', True)]:
    for ticker in ['ADVANC', 'KBANK']:
        fname = f"error_analysis_{ticker}_next_day.csv" if is_next_day else f"error_analysis_{ticker}.csv"
        path = os.path.join(task_dir, 'backtest', fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        y_true = df['Actual_Direction'].values
        y_pred = df['Pred_Direction'].values
        y_prob = df['Prob_Up'].values if 'Prob_Up' in df.columns else y_pred.astype(float)
        
        df['Year'] = pd.to_datetime(df['Date']).dt.year
        acc = accuracy_score(y_true, y_pred) * 100
        bal_acc = balanced_accuracy_score(y_true, y_pred) * 100
        f1 = f1_score(y_true, y_pred, zero_division=0) * 100
        try:
            auc = roc_auc_score(y_true, y_prob)
        except:
            auc = 0.5
        brier = brier_score_loss(y_true, y_prob)
        
        y_metrics = {}
        for yr in [2024, 2025, 2026]:
            sub = df[df['Year'] == yr]
            if len(sub) > 0:
                y_a = accuracy_score(sub['Actual_Direction'], sub['Pred_Direction']) * 100
                y_ba = balanced_accuracy_score(sub['Actual_Direction'], sub['Pred_Direction']) * 100
                try:
                    y_auc = roc_auc_score(sub['Actual_Direction'], sub['Prob_Up'])
                except:
                    y_auc = 0.5
                y_br = brier_score_loss(sub['Actual_Direction'], sub['Prob_Up'])
                y_metrics[yr] = (y_a, y_ba, y_auc, y_br)
            else:
                y_metrics[yr] = (np.nan, np.nan, np.nan, np.nan)
                
        records.append({
            'Task': f"{'Next-Day' if is_next_day else 'Same-Day'} Direction (Task 2)",
            'Ticker': ticker,
            'Type': 'Classification',
            'Overall Acc (%)': round(acc, 2),
            'Overall Bal Acc (%)': round(bal_acc, 2),
            'Overall F1 (%)': round(f1, 2),
            'Overall AUC': round(auc, 4),
            'Overall Brier': round(brier, 4),
            '2024 Acc/BalAcc/AUC/Brier': f"{y_metrics[2024][0]:.1f}% / {y_metrics[2024][1]:.1f}% / {y_metrics[2024][2]:.3f} / {y_metrics[2024][3]:.3f}",
            '2025 Acc/BalAcc/AUC/Brier': f"{y_metrics[2025][0]:.1f}% / {y_metrics[2025][1]:.1f}% / {y_metrics[2025][2]:.3f} / {y_metrics[2025][3]:.3f}",
            '2026 Acc/BalAcc/AUC/Brier': f"{y_metrics[2026][0]:.1f}% / {y_metrics[2026][1]:.1f}% / {y_metrics[2026][2]:.3f} / {y_metrics[2026][3]:.3f}"
        })

# 3. Task 3 Even/Odd
for task_dir, is_next_day in [('task3_evenodd', False), ('task3_next_day_evenodd', True)]:
    for ticker in ['ADVANC', 'KBANK']:
        fname = f"error_analysis_{ticker}_next_day.csv" if is_next_day else f"error_analysis_{ticker}.csv"
        path = os.path.join(task_dir, 'backtest', fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        y_true = df['Actual_EvenOdd'].values
        y_pred = df['Pred_EvenOdd'].values
        y_prob = df['Prob_Even'].values if 'Prob_Even' in df.columns else y_pred.astype(float)
        
        df['Year'] = pd.to_datetime(df['Date']).dt.year
        acc = accuracy_score(y_true, y_pred) * 100
        bal_acc = balanced_accuracy_score(y_true, y_pred) * 100
        f1 = f1_score(y_true, y_pred, zero_division=0) * 100
        try:
            auc = roc_auc_score(y_true, y_prob)
        except:
            auc = 0.5
        brier = brier_score_loss(y_true, y_prob)
        
        y_metrics = {}
        for yr in [2024, 2025, 2026]:
            sub = df[df['Year'] == yr]
            if len(sub) > 0:
                y_a = accuracy_score(sub['Actual_EvenOdd'], sub['Pred_EvenOdd']) * 100
                y_ba = balanced_accuracy_score(sub['Actual_EvenOdd'], sub['Pred_EvenOdd']) * 100
                try:
                    y_auc = roc_auc_score(sub['Actual_EvenOdd'], sub['Prob_Even'])
                except:
                    y_auc = 0.5
                y_br = brier_score_loss(sub['Actual_EvenOdd'], sub['Prob_Even'])
                y_metrics[yr] = (y_a, y_ba, y_auc, y_br)
            else:
                y_metrics[yr] = (np.nan, np.nan, np.nan, np.nan)
                
        records.append({
            'Task': f"{'Next-Day' if is_next_day else 'Same-Day'} Even/Odd (Task 3)",
            'Ticker': ticker,
            'Type': 'Classification',
            'Overall Acc (%)': round(acc, 2),
            'Overall Bal Acc (%)': round(bal_acc, 2),
            'Overall F1 (%)': round(f1, 2),
            'Overall AUC': round(auc, 4),
            'Overall Brier': round(brier, 4),
            '2024 Acc/BalAcc/AUC/Brier': f"{y_metrics[2024][0]:.1f}% / {y_metrics[2024][1]:.1f}% / {y_metrics[2024][2]:.3f} / {y_metrics[2024][3]:.3f}",
            '2025 Acc/BalAcc/AUC/Brier': f"{y_metrics[2025][0]:.1f}% / {y_metrics[2025][1]:.1f}% / {y_metrics[2025][2]:.3f} / {y_metrics[2025][3]:.3f}",
            '2026 Acc/BalAcc/AUC/Brier': f"{y_metrics[2026][0]:.1f}% / {y_metrics[2026][1]:.1f}% / {y_metrics[2026][2]:.3f} / {y_metrics[2026][3]:.3f}"
        })

df_res = pd.DataFrame(records)
df_res.to_csv('results_before/baseline_metrics_summary.csv', index=False)
with open('results_before/baseline_metrics_summary.md', 'w') as f:
    f.write('# Baseline Metrics Summary (12 Experiment Sets - Before Pruning)\n\n')
    f.write(df_to_markdown_simple(df_res))
print("Successfully generated results_before/baseline_metrics_summary.csv and .md")
