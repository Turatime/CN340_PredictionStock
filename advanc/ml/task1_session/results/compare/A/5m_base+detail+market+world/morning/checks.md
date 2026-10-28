# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 41 days 2026-06-30..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 30, tuning days 41, train days 41 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: spx_ovn=0.334, pre_close_ret=0.311, morn_ret=0.175 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 2.52e+01 to 1.47e+02 (ratio 6x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +0.4% / val +0.5%; RandomForest train +0.3% / val +0.5%; HistGB train +0.3% / val +0.5%; ANN train +0.4% / val +0.0%; flagged: none |
| S1 chosen model (Ridge) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.791, p 0.781, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | -0.3676 | 1.1476 | 1.0341 |
| test | -0.3777 | 1.5671 | 0.8618 |
