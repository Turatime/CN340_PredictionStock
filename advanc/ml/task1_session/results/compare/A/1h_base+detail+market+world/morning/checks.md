# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 621 days 2024-01-31..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 465, tuning days 621, train days 621 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: rel_ret_1d=0.135, nk_ovn=0.132, ret_5d=0.112 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 3.71e+01 to 2.65e+02 (ratio 7x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +0.9% / val +1.3%; RandomForest train +5.0% / val +4.7%; HistGB train +9.4% / val +6.3%; ANN train +0.1% / val +0.0%; flagged: none |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 2.039, p 0.972, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | -0.2713 | 0.5962 | 0.7505 |
| test | -0.2361 | 0.5303 | 0.6900 |
