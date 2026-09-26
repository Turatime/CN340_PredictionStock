import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, log_loss, brier_score_loss, roc_auc_score, balanced_accuracy_score

# 1. Unsupervised Multicollinearity Pruning (Phase A)
def prune_collinear_features(df_train, feature_cols, threshold=0.88, verbose=False):
    """Drop redundant collinear features (|corr| >= threshold) on the training set."""
    # Priority rules:
    # - If Overnight_Gap vs Intraday_Return: drop Intraday_Return, KEEP Overnight_Gap (user rule)
    # - If Dist_EMA vs Price_vs_SMA: drop Dist_EMA, keep simpler Price_vs_SMA
    # - If Price_Fractional vs Tick_Spread: drop Tick_Spread, keep Price_Fractional
    # - If Norm_Intraday_Range vs Market_Urgency: drop Market_Urgency
    # - If Garman_Klass_Vol vs Parkinson_Vol: drop Parkinson_Vol
    # - If ROC_1D vs VWAP_Slope: drop VWAP_Slope
    
    corr_matrix = df_train[feature_cols].corr().abs()
    to_drop = set()
    
    # Priority drops
    for f1 in feature_cols:
        for f2 in feature_cols:
            if f1 != f2 and f1 not in to_drop and f2 not in to_drop:
                r = corr_matrix.loc[f1, f2]
                if r >= threshold:
                    pair = {f1, f2}
                    if 'Overnight_Gap' in pair and 'Intraday_Return' in pair:
                        to_drop.add('Intraday_Return')
                    elif 'Adj_Overnight_Gap' in pair and 'Intraday_Return' in pair:
                        to_drop.add('Intraday_Return')
                    elif 'Price_vs_SMA5' in pair and 'Dist_EMA5' in pair:
                        to_drop.add('Dist_EMA5')
                    elif 'Price_vs_SMA20' in pair and 'Dist_EMA20' in pair:
                        to_drop.add('Dist_EMA20')
                    elif 'Price_vs_SMA20' in pair and 'Dist_EMA10' in pair:
                        to_drop.add('Dist_EMA10')
                    elif 'Dist_EMA10' in pair and 'Dist_EMA5' in pair:
                        to_drop.add('Dist_EMA10')
                    elif 'Dist_EMA20' in pair and 'Dist_EMA10' in pair:
                        to_drop.add('Dist_EMA10')
                    elif 'Price_Fractional' in pair and 'Tick_Spread' in pair:
                        to_drop.add('Tick_Spread')
                    elif 'Norm_Intraday_Range' in pair and 'Market_Urgency' in pair:
                        to_drop.add('Market_Urgency')
                    elif 'Garman_Klass_Vol' in pair and 'Parkinson_Vol' in pair:
                        to_drop.add('Parkinson_Vol')
                    elif 'ROC_1D' in pair and 'VWAP_Slope' in pair:
                        to_drop.add('VWAP_Slope')
                    elif 'Price_vs_SMA5' in pair and 'ROC_3D' in pair:
                        to_drop.add('ROC_3D')
                    elif 'Price_vs_SMA20' in pair and 'EMA_Cross_5_20' in pair:
                        to_drop.add('EMA_Cross_5_20')
                    elif 'Price_vs_SMA20' in pair and 'BB_PercentB' in pair:
                        to_drop.add('BB_PercentB')
                    elif 'Stoch_K' in pair and 'BB_PercentB' in pair:
                        to_drop.add('BB_PercentB')
                    else:
                        # Drop the one with higher average correlation to all other features
                        avg_r1 = corr_matrix.loc[f1].drop([f1, f2]).mean()
                        avg_r2 = corr_matrix.loc[f2].drop([f1, f2]).mean()
                        drop_f = f1 if avg_r1 > avg_r2 else f2
                        to_drop.add(drop_f)
                        
    kept = [f for f in feature_cols if f not in to_drop]
    if verbose:
        print(f"   [Phase A] Dropped {len(to_drop)} collinear features: {sorted(list(to_drop))}")
        print(f"   [Phase A] Remaining features ({len(kept)}): {kept}")
    return kept

# 2. Nested Backward Elimination with 1-SE Rule (Phase B)
def nested_backward_elimination(df_train, feature_cols, target_col, task_type='classification', n_splits=3, embargo=5, min_features=4, verbose=True):
    """
    Perform backward elimination strictly inside df_train using 3 expanding inner walk-forward splits.
    Metric:
      - classification: log-loss (or brier score)
      - regression: return MAE
    Selection: 1-SE rule (most parsimonious model within 1 SE of the best).
    """
    N = len(df_train)
    # Define 3 expanding inner splits
    # E.g. split points: 55%, 70%, 85%
    split_points = [int(0.55 * N), int(0.70 * N), int(0.85 * N)]
    inner_splits = []
    for s_idx, sp in enumerate(split_points):
        val_end = split_points[s_idx + 1] if s_idx + 1 < len(split_points) else N
        tr_sub = df_train.iloc[:sp - embargo].copy()
        val_sub = df_train.iloc[sp:val_end].copy()
        inner_splits.append((tr_sub, val_sub))
        
    def evaluate_features(feats):
        split_scores = []
        for tr_sub, val_sub in inner_splits:
            X_tr = tr_sub[feats].values
            y_tr = tr_sub[target_col].values
            X_val = val_sub[feats].values
            y_val = val_sub[target_col].values
            
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_tr)
            X_val_sc = scaler.transform(X_val)
            
            if task_type == 'regression':
                model = Ridge(alpha=1.0, random_state=42)
                model.fit(X_tr_sc, y_tr)
                preds = model.predict(X_val_sc)
                score = mean_absolute_error(y_val, preds)
            else:
                model = LogisticRegression(C=0.1, penalty='l2', max_iter=500, random_state=42)
                model.fit(X_tr_sc, y_tr)
                probs = model.predict_proba(X_val_sc)[:, 1]
                # Log-loss with clip
                probs_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
                score = log_loss(y_val, probs_clipped)
            split_scores.append(score)
            
        mean_score = np.mean(split_scores)
        se_score = np.std(split_scores, ddof=1) / np.sqrt(len(split_scores))
        return mean_score, se_score
        
    current_features = list(feature_cols)
    history = []
    
    # Initial score
    mean_sc, se_sc = evaluate_features(current_features)
    history.append({
        'features': list(current_features),
        'dropped': None,
        'mean_score': mean_sc,
        'se_score': se_sc,
        'k': len(current_features)
    })
    
    while len(current_features) > min_features:
        best_candidate = None
        best_drop = None
        best_mean = float('inf')
        best_se = float('inf')
        
        for feat in current_features:
            if feat in ['Overnight_Gap', 'Adj_Overnight_Gap']:
                # Do not drop primary morning gap anchor
                continue
            cand_features = [f for f in current_features if f != feat]
            m_sc, s_sc = evaluate_features(cand_features)
            if m_sc < best_mean:
                best_mean = m_sc
                best_se = s_sc
                best_drop = feat
                best_candidate = cand_features
                
        if best_drop is None:
            break
            
        current_features = best_candidate
        history.append({
            'features': list(current_features),
            'dropped': best_drop,
            'mean_score': best_mean,
            'se_score': best_se,
            'k': len(current_features)
        })
        
    # 1-SE Rule
    best_idx = min(range(len(history)), key=lambda i: history[i]['mean_score'])
    best_step = history[best_idx]
    threshold_1se = best_step['mean_score'] + best_step['se_score']
    
    # Find all steps within 1-SE threshold
    eligible = [h for h in history if h['mean_score'] <= threshold_1se]
    # Pick the most parsimonious (smallest k)
    selected_step = min(eligible, key=lambda h: (h['k'], h['mean_score']))
    
    if verbose:
        print(f"   [Phase B] Best Mean Score: {best_step['mean_score']:.4f} (k={best_step['k']}), 1-SE Threshold: {threshold_1se:.4f}")
        print(f"   [Phase B] 1-SE Parsimonious Selected: k={selected_step['k']} features, Score: {selected_step['mean_score']:.4f}")
        print(f"   [Phase B] Selected Features: {selected_step['features']}")
        
    return selected_step['features'], history

print("Functions defined.")

from task1_next_day_price.features.task_features import build_next_day_features as b_t1_nd, NEXT_DAY_FEATURES
from task2_next_day_direction.features.task_features import build_next_day_features as b_t2_nd, NEXT_DAY_DIR_FEATURES
from task3_next_day_evenodd.features.task_features import build_next_day_features as b_t3_nd, NEXT_DAY_EO_FEATURES

print("\n" + "="*70)
print("TESTING BACKWARD ELIMINATION ON NEXT-DAY TASKS (FOLD 1 TRAIN: 2021-2023)")
print("="*70)

for ticker in ['ADVANC', 'KBANK']:
    raw = pd.read_csv(f'data/{ticker}_full_2021_2026.csv')
    ts = 1.0 if ticker == 'ADVANC' else 0.5
    
    # Task 2 Next Day
    print(f"\n--- [TASK 2 NEXT-DAY DIRECTION] {ticker} ---")
    df_t2 = b_t2_nd(raw, ts)
    df_t2['Date'] = pd.to_datetime(df_t2['Date'])
    tr_t2 = df_t2[(df_t2['Date'] >= '2021-01-01') & (df_t2['Date'] <= '2023-12-31')].iloc[:-5]
    
    # Phase A
    kept_a = prune_collinear_features(tr_t2, NEXT_DAY_DIR_FEATURES, threshold=0.88, verbose=True)
    # Phase B
    sel_feats, hist = nested_backward_elimination(tr_t2, kept_a, 'Y_Direction_Next', task_type='classification', verbose=True)
    
    # Task 1 Next Day
    print(f"\n--- [TASK 1 NEXT-DAY PRICE/RETURN] {ticker} ---")
    df_t1 = b_t1_nd(raw, ts)
    df_t1['Date'] = pd.to_datetime(df_t1['Date'])
    tr_t1 = df_t1[(df_t1['Date'] >= '2021-01-01') & (df_t1['Date'] <= '2023-12-31')].iloc[:-5]
    kept_a_t1 = prune_collinear_features(tr_t1, NEXT_DAY_FEATURES, threshold=0.88, verbose=True)
    sel_feats_t1, hist_t1 = nested_backward_elimination(tr_t1, kept_a_t1, 'Y_Return_Next', task_type='regression', verbose=True)

    # Task 3 Next Day
    print(f"\n--- [TASK 3 NEXT-DAY EVENODD] {ticker} ---")
    df_t3 = b_t3_nd(raw, ts)
    df_t3['Date'] = pd.to_datetime(df_t3['Date'])
    tr_t3 = df_t3[(df_t3['Date'] >= '2021-01-01') & (df_t3['Date'] <= '2023-12-31')].iloc[:-5]
    kept_a_t3 = prune_collinear_features(tr_t3, NEXT_DAY_EO_FEATURES, threshold=0.88, verbose=True)
    sel_feats_t3, hist_t3 = nested_backward_elimination(tr_t3, kept_a_t3, 'Y_EvenOdd_Next', task_type='classification', verbose=True)

