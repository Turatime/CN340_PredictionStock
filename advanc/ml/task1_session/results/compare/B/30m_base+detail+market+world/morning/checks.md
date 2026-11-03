# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 317 days 2025-01-03..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 237, tuning days 317, train days 317 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: d_last30_ret=0.191, dow=0.154, ma_dist_5=0.150 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 1.41e+00 to 1.38e+02 (ratio 98x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +0.6% / val +1.1%; RandomForest train +3.4% / val +1.0%; HistGB train +9.4% / val -6.1%; ANN train +0.1% / val -0.2%; flagged: ['HistGB', 'ANN'] |
| S1 chosen model (Ridge) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.480, p 0.683, n 60 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | 0.0021 | 0.0445 | 0.8114 |
| test | -0.1155 | 0.3390 | 0.6898 |
