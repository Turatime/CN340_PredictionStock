# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 397 days 2025-01-03..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 297, tuning days 397, train days 397 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: nk_ovn=0.178, d_last30_ret=0.177, rel_ret_1d=0.148 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 3.26e-01 to 1.62e+02 (ratio 496x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +1.0% / val +2.0%; RandomForest train +5.0% / val +4.4%; HistGB train +13.0% / val +4.8%; ANN train +0.1% / val +0.4%; flagged: none |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 1.661, p 0.943, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | -0.2693 | 1.2842 | 0.7886 |
| test | -0.2292 | 1.5441 | 0.6772 |
