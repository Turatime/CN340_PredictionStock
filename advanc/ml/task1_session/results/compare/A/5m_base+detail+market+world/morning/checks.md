# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 279 days 2025-07-01..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 209, tuning days 279, train days 279 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: d_last30_ret=0.143, vola_20=0.128, mkt_aft_ret=0.093 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 3.30e-01 to 5.07e+02 (ratio 1537x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +1.0% / val +0.7%; RandomForest train +2.6% / val +2.0%; HistGB train +7.7% / val +3.0%; ANN train -0.0% / val +0.0%; flagged: none |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.620, p 0.729, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | -0.4434 | 1.2308 | 0.7503 |
| test | -0.2094 | 1.1844 | 0.7169 |
