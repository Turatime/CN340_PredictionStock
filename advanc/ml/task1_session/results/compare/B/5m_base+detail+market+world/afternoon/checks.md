# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 200 days 2025-06-30..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 150, tuning days 200, train days 200 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: last30_ret=0.209, h_morn_ret=0.143, h_gap=0.129 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 1.41e+00 to 1.19e+02 (ratio 85x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +0.2% / val +0.3%; RandomForest train +0.8% / val +0.8%; HistGB train +7.5% / val +2.2%; ANN train +0.1% / val +0.0%; flagged: none |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.236, p 0.593, n 60 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | 0.0206 | 0.1103 | 0.8275 |
| test | 0.0156 | 0.1863 | 0.7445 |
