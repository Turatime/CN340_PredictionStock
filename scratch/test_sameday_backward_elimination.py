import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd
from scratch.test_backward_elimination import prune_collinear_features, nested_backward_elimination
from task1_price.features.task_features import build_features as b_t1_sd, TASK1_ADVANC_FEATURES, TASK1_KBANK_FEATURES
from task2_direction.features.task_features import build_features as b_t2_sd, TASK2_ADVANC_FEATURES, TASK2_KBANK_FEATURES
from task3_evenodd.features.task_features import build_features as b_t3_sd, TASK3_ADVANC_FEATURES, TASK3_KBANK_FEATURES

print("="*70)
print("TESTING BACKWARD ELIMINATION ON SAME-DAY TASKS (FOLD 1 TRAIN: 2021-2023)")
print("="*70)

for ticker in ['ADVANC', 'KBANK']:
    raw = pd.read_csv(f'data/{ticker}_full_2021_2026.csv')
    ts = 1.0 if ticker == 'ADVANC' else 0.5
    
    # Task 1 Same-Day
    print(f"\n--- [TASK 1 SAME-DAY PRICE/RETURN] {ticker} ---")
    df_t1 = b_t1_sd(raw, ts)
    df_t1['Date'] = pd.to_datetime(df_t1['Date'])
    tr_t1 = df_t1[(df_t1['Date'] >= '2021-01-01') & (df_t1['Date'] <= '2023-12-31')].iloc[:-5]
    f1_list = TASK1_ADVANC_FEATURES if ticker == 'ADVANC' else TASK1_KBANK_FEATURES
    kept_a1 = prune_collinear_features(tr_t1, f1_list, threshold=0.88, verbose=True)
    sel1, _ = nested_backward_elimination(tr_t1, kept_a1, 'Y_Price_Return', task_type='regression', verbose=True)

    # Task 2 Same-Day
    print(f"\n--- [TASK 2 SAME-DAY DIRECTION] {ticker} ---")
    df_t2 = b_t2_sd(raw, ts)
    df_t2['Date'] = pd.to_datetime(df_t2['Date'])
    tr_t2 = df_t2[(df_t2['Date'] >= '2021-01-01') & (df_t2['Date'] <= '2023-12-31')].iloc[:-5]
    f2_list = TASK2_ADVANC_FEATURES if ticker == 'ADVANC' else TASK2_KBANK_FEATURES
    kept_a2 = prune_collinear_features(tr_t2, f2_list, threshold=0.88, verbose=True)
    sel2, _ = nested_backward_elimination(tr_t2, kept_a2, 'Y_Direction', task_type='classification', verbose=True)

    # Task 3 Same-Day
    print(f"\n--- [TASK 3 SAME-DAY EVENODD] {ticker} ---")
    df_t3 = b_t3_sd(raw, ts)
    df_t3['Date'] = pd.to_datetime(df_t3['Date'])
    tr_t3 = df_t3[(df_t3['Date'] >= '2021-01-01') & (df_t3['Date'] <= '2023-12-31')].iloc[:-5]
    f3_list = TASK3_ADVANC_FEATURES if ticker == 'ADVANC' else TASK3_KBANK_FEATURES
    kept_a3 = prune_collinear_features(tr_t3, f3_list, threshold=0.88, verbose=True)
    sel3, _ = nested_backward_elimination(tr_t3, kept_a3, 'Y_EvenOdd', task_type='classification', verbose=True)

