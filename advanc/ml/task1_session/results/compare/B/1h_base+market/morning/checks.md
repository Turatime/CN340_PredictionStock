# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 541 days 2024-01-31..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 405, tuning days 541, train days 541 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: close_loc=0.152, rel_ret_1d=0.150, ma_dist_5=0.142 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 3.26e-01 to 2.71e+02 (ratio 832x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +0.9% / val +1.1%; RandomForest train +3.9% / val -2.7%; HistGB train +8.6% / val -4.4%; ANN train +0.1% / val +0.1%; flagged: ['RandomForest', 'HistGB'] |
| S1 chosen model (Ridge) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.367, p 0.642, n 60 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | -0.0069 | 0.1341 | 0.8982 |
| test | -0.2882 | 0.5104 | 0.6750 |
