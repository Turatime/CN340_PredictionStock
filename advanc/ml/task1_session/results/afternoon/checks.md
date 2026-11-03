# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 318 days 2025-01-02..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 238, tuning days 318, train days 318 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: last30_ret=0.197, h_vola_20=0.125, nk_since=0.113 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 6.37e-01 to 2.91e+02 (ratio 457x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +0.2% / val +0.3%; RandomForest train +3.2% / val +2.1%; HistGB train +13.3% / val +2.1%; ANN train -0.1% / val +0.2%; flagged: ['HistGB'] |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat -1.089, p 0.140, n 60 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | -0.0392 | 0.4196 | 0.7997 |
| test | -0.2734 | 0.8388 | 0.6139 |
