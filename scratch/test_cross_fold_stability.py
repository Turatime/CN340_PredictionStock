import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd
from scratch.test_backward_elimination import prune_collinear_features, nested_backward_elimination
from task1_next_day_price.features.task_features import build_next_day_features as b_t1_nd, NEXT_DAY_FEATURES
from task2_next_day_direction.features.task_features import build_next_day_features as b_t2_nd, NEXT_DAY_DIR_FEATURES
from task3_next_day_evenodd.features.task_features import build_next_day_features as b_t3_nd, NEXT_DAY_EO_FEATURES

FOLDS = [
    ('Fold 1', '2021-01-01', '2023-12-31'),
    ('Fold 2', '2022-01-01', '2024-12-31'),
    ('Fold 3', '2023-01-01', '2025-12-31'),
]

for ticker in ['ADVANC', 'KBANK']:
    raw = pd.read_csv(f'data/{ticker}_full_2021_2026.csv')
    ts = 1.0 if ticker == 'ADVANC' else 0.5
    
    print(f"\n=================== [TASK 2 NEXT-DAY DIRECTION: {ticker}] Cross-Fold Stability ===================")
    df_t2 = b_t2_nd(raw, ts)
    df_t2['Date'] = pd.to_datetime(df_t2['Date'])
    
    fold_feats = {}
    for f_label, start, end in FOLDS:
        tr = df_t2[(df_t2['Date'] >= start) & (df_t2['Date'] <= end)].iloc[:-5]
        kept_a = prune_collinear_features(tr, NEXT_DAY_DIR_FEATURES, threshold=0.88, verbose=False)
        sel_feats, _ = nested_backward_elimination(tr, kept_a, 'Y_Direction_Next', task_type='classification', verbose=False)
        fold_feats[f_label] = sel_feats
        print(f"  {f_label} ({start[:4]}-{end[:4]}): {len(sel_feats)} features -> {sel_feats}")
        
    # Intersection & Union
    all_f = set().union(*fold_feats.values())
    print("  Feature frequency across folds:")
    for f in sorted(list(all_f)):
        cnt = sum(1 for f_set in fold_feats.values() if f in f_set)
        print(f"    {f:25s}: {cnt}/3 folds")

