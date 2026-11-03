# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 280 days 2025-06-30..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 210, tuning days 280, train days 280 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: last30_ret=0.239, last_bar_ret=0.220, nk_since=0.217 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 3.08e-01 to 5.08e+02 (ratio 1651x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | NO | Ridge train +0.7% / val +1.6%; RandomForest train +3.4% / val +2.3%; HistGB train +13.7% / val +2.6%; ANN train -0.2% / val -1.2%; flagged: ['HistGB', 'ANN'] |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 1.107, p 0.859, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | -0.1357 | 1.2204 | 0.8459 |
| test | -0.1630 | 1.1742 | 0.7692 |
