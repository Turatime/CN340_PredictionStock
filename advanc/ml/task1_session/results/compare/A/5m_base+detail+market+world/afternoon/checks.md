# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 42 days 2026-06-29..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 31, tuning days 42, train days 42 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: nk_since=0.360, first_hour_ret=0.237, morn_ret_today=0.233 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 1.28e+01 to 1.98e+02 (ratio 16x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +13.3% / val +14.8%; RandomForest train +8.2% / val +5.5%; HistGB train +40.6% / val +12.3%; ANN train -0.3% / val -0.1%; flagged: ['HistGB', 'ANN'] |
| S1 chosen model (Ridge) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.856, p 0.799, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | 0.1532 | 0.4617 | 1.0060 |
| test | 0.0727 | 0.6630 | 0.8326 |
