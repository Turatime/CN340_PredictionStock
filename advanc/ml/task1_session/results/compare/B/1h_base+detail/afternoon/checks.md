# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | NO | 15 sampled rows; mismatches: ['2024-07-24'] |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 543 days 2024-01-31..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 407, tuning days 543, train days 543 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: last30_ret=0.132, h_range_1d=0.106, first_hour_ret=0.062 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 7.87e-01 to 2.71e+02 (ratio 344x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +0.2% / val +0.2%; RandomForest train +3.4% / val +0.7%; HistGB train +8.2% / val -2.2%; ANN train +0.1% / val +0.4%; flagged: ['HistGB'] |
| S1 chosen model (RandomForest) beats naive on test with DM one-sided p < 0.05 | NO | DM stat -1.551, p 0.063, n 60 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | -0.0350 | 0.2194 | 0.8031 |
| test | -0.2433 | 0.5132 | 0.6185 |
