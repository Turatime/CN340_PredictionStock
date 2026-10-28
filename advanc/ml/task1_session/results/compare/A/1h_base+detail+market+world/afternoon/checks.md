# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 621 days 2024-01-31..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 465, tuning days 621, train days 621 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: last30_ret=0.151, last_bar_ret=0.148, h_range_1d=0.094 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 3.43e+01 to 2.65e+02 (ratio 8x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +0.4% / val +2.7%; RandomForest train +3.8% / val +7.5%; HistGB train +9.6% / val +11.2%; ANN train -0.0% / val +0.7%; flagged: none |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat -0.796, p 0.218, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | -0.1051 | 0.5294 | 0.7334 |
| test | -0.1647 | 0.5317 | 0.7134 |
