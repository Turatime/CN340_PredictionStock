import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, log_loss, mean_absolute_error
from scipy.stats import spearmanr

from task1_next_day_price.features.task_features import build_next_day_features as b_t1_nd, get_feature_columns as get_t1_nd
from task2_next_day_direction.features.task_features import build_next_day_features as b_t2_nd, get_feature_columns as get_t2_nd
from task3_next_day_evenodd.features.task_features import build_next_day_features as b_t3_nd, get_feature_columns as get_t3_nd
from task1_price.features.task_features import build_features as b_t1_sd, get_feature_columns as get_t1_sd
from task2_direction.features.task_features import build_features as b_t2_sd, get_feature_columns as get_t2_sd
from task3_evenodd.features.task_features import build_features as b_t3_sd, get_feature_columns as get_t3_sd

# no import

def r2_zero(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred)**2)
    ss_zero = np.sum(y_true**2)
    return 1.0 - (ss_res / ss_zero) if ss_zero > 0 else 0.0

FOLDS = [
    {'fold': 1, 'tr_start': '2021-01-01', 'tr_end': '2023-12-31', 'te_start': '2024-01-01', 'te_end': '2024-12-31'},
    {'fold': 2, 'tr_start': '2022-01-01', 'tr_end': '2024-12-31', 'te_start': '2025-01-01', 'te_end': '2025-12-31'},
    {'fold': 3, 'tr_start': '2023-01-01', 'tr_end': '2025-12-31', 'te_start': '2026-01-01', 'te_end': '2026-12-31'}
]

SEEDS = [42, 43, 44, 45, 46]

print("Running 5-Seed Evaluation and Baseline Comparisons...")

# Test Next-Day tasks across 5 seeds
nd_results = []
for ticker in ['ADVANC', 'KBANK']:
    raw = pd.read_csv(f'data/{ticker}_full_2021_2026.csv')
    ts = 1.0 if ticker == 'ADVANC' else 0.5
    
    # Task 1 Next-Day
    df_t1 = b_t1_nd(raw, ts)
    df_t1['Date'] = pd.to_datetime(df_t1['Date'])
    f_cols_t1 = get_t1_nd(ticker)
    
    seed_maes, seed_r2s, seed_ics, seed_dirs = [], [], [], []
    for seed in SEEDS:
        oos_true, oos_pred = [], []
        for f_cfg in FOLDS:
            tr = df_t1[(df_t1['Date'] >= f_cfg['tr_start']) & (df_t1['Date'] <= f_cfg['tr_end'])].iloc[:-5]
            te = df_t1[(df_t1['Date'] >= f_cfg['te_start']) & (df_t1['Date'] <= f_cfg['te_end'])]
            
            sc = StandardScaler()
            X_tr = sc.fit_transform(tr[f_cols_t1].values)
            X_te = sc.transform(te[f_cols_t1].values)
            y_tr = tr['Y_Return_Next'].values
            y_te = te['Y_Return_Next'].values
            
            model = Ridge(alpha=1.0, random_state=seed)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            oos_true.extend(y_te)
            oos_pred.extend(preds)
            
        oos_true = np.array(oos_true)
        oos_pred = np.array(oos_pred)
        mae = mean_absolute_error(oos_true, oos_pred)
        r2 = r2_zero(oos_true, oos_pred)
        ic, _ = spearmanr(oos_true, oos_pred)
        d_acc = accuracy_score(oos_true > 0, oos_pred > 0) * 100
        seed_maes.append(mae * 100)
        seed_r2s.append(r2)
        seed_ics.append(ic)
        seed_dirs.append(d_acc)
        
    nd_results.append({
        'Task': 'Next-Day Price (T1)',
        'Ticker': ticker,
        'Pruned Features': f_cols_t1,
        'MAE (%)': f"{np.mean(seed_maes):.3f} +- {np.std(seed_maes):.3f}",
        'R2 vs Zero': f"{np.mean(seed_r2s):.4f} +- {np.std(seed_r2s):.4f}",
        'Spearman IC': f"{np.mean(seed_ics):.4f} +- {np.std(seed_ics):.4f}",
        'Dir Acc (%)': f"{np.mean(seed_dirs):.2f} +- {np.std(seed_dirs):.2f}"
    })

    # Task 2 Next-Day
    df_t2 = b_t2_nd(raw, ts)
    df_t2['Date'] = pd.to_datetime(df_t2['Date'])
    f_cols_t2 = get_t2_nd(ticker)
    
    seed_accs, seed_bals, seed_aucs, seed_briers = [], [], [], []
    for seed in SEEDS:
        oos_true, oos_pred, oos_prob = [], [], []
        for f_cfg in FOLDS:
            tr = df_t2[(df_t2['Date'] >= f_cfg['tr_start']) & (df_t2['Date'] <= f_cfg['tr_end'])].iloc[:-5]
            te = df_t2[(df_t2['Date'] >= f_cfg['te_start']) & (df_t2['Date'] <= f_cfg['te_end'])]
            
            sc = StandardScaler()
            X_tr = sc.fit_transform(tr[f_cols_t2].values)
            X_te = sc.transform(te[f_cols_t2].values)
            y_tr = tr['Y_Direction_Next'].values
            y_te = te['Y_Direction_Next'].values
            
            model = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            probs = model.predict_proba(X_te)[:, 1]
            oos_true.extend(y_te)
            oos_pred.extend(preds)
            oos_prob.extend(probs)
            
        oos_true = np.array(oos_true)
        oos_pred = np.array(oos_pred)
        oos_prob = np.array(oos_prob)
        acc = accuracy_score(oos_true, oos_pred) * 100
        bal = balanced_accuracy_score(oos_true, oos_pred) * 100
        try:
            auc = roc_auc_score(oos_true, oos_prob)
        except:
            auc = 0.5
        brier = np.mean((oos_prob - oos_true)**2)
        seed_accs.append(acc)
        seed_bals.append(bal)
        seed_aucs.append(auc)
        seed_briers.append(brier)
        
    nd_results.append({
        'Task': 'Next-Day Direction (T2)',
        'Ticker': ticker,
        'Pruned Features': f_cols_t2,
        'Acc (%)': f"{np.mean(seed_accs):.2f} +- {np.std(seed_accs):.2f}",
        'Bal Acc (%)': f"{np.mean(seed_bals):.2f} +- {np.std(seed_bals):.2f}",
        'AUC': f"{np.mean(seed_aucs):.4f} +- {np.std(seed_aucs):.4f}",
        'Brier': f"{np.mean(seed_briers):.4f} +- {np.std(seed_briers):.4f}"
    })

print(pd.DataFrame(nd_results).to_string(index=False))
