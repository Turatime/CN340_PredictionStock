# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 26 days 2026-07-21..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 19, tuning days 26, train days 26 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: spx_ovn=0.375, morn_ret=0.296, ret_1d=0.292 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 7.86e+01 to 9.00e+01 (ratio 1x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +1.6% / val -2.0%; RandomForest train +1.6% / val -2.2%; HistGB train +1.6% / val -2.0%; ANN train -0.2% / val +0.2%; flagged: ['Ridge', 'RandomForest', 'HistGB'] |
| S1 chosen model (ANN) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.610, p 0.725, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | -0.0072 | 0.2035 | 1.2819 |
| test | -0.0641 | 0.1652 | 0.8726 |
