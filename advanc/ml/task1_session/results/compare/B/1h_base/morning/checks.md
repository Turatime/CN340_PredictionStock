# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 543 days 2024-01-31..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 407, tuning days 543, train days 543 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: ma_dist_5=0.143, ret_1d=0.124, rsi_14=0.081 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 1.03e+01 to 2.39e+02 (ratio 23x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +0.7% / val +1.2%; RandomForest train +3.8% / val -1.1%; HistGB train +6.6% / val -4.1%; ANN train -0.1% / val -0.0%; flagged: ['RandomForest', 'HistGB', 'ANN'] |
| S1 chosen model (Ridge) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.574, p 0.716, n 60 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | -0.0819 | 0.2836 | 0.8489 |
| test | -0.5696 | 1.2160 | 0.5987 |
