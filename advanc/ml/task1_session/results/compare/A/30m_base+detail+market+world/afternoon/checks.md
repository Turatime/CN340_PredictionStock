# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 398 days 2025-01-02..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 298, tuning days 398, train days 398 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: last30_ret=0.219, nk_since=0.134, h_range_1d=0.106 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 3.07e-01 to 2.77e+02 (ratio 901x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +0.4% / val +1.4%; RandomForest train +4.6% / val +3.8%; HistGB train +13.3% / val +6.7%; ANN train +0.1% / val -0.6%; flagged: ['ANN'] |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat -0.352, p 0.364, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | -0.1727 | 0.8891 | 0.7491 |
| test | -0.2018 | 0.9632 | 0.6469 |
