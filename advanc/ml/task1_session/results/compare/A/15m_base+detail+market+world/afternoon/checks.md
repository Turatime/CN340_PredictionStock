# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 176 days 2025-12-01..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 132, tuning days 176, train days 176 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: last30_ret=0.260, gap_today=0.237, h_gap=0.216 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 1.42e+00 to 2.07e+02 (ratio 145x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +0.4% / val +1.1%; RandomForest train +0.9% / val +1.7%; HistGB train +10.8% / val +9.1%; ANN train +0.0% / val +0.5%; flagged: none |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 2.627, p 0.992, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | -0.0975 | 0.5575 | 0.7488 |
| test | -0.1654 | 0.8412 | 0.7185 |
