# Checks: morning round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 175 days 2025-12-02..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 131, tuning days 175, train days 175 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: nk_ovn=0.229, rel_ret_1d=0.105, dow=0.094 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 1.42e+00 to 5.92e+02 (ratio 416x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +0.8% / val +0.6%; RandomForest train +1.7% / val +2.4%; HistGB train +11.1% / val +4.3%; ANN train +0.2% / val +0.2%; flagged: none |
| S1 chosen model (HistGB) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 2.571, p 0.991, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | -0.3689 | 1.0885 | 0.7242 |
| test | -0.3537 | 1.0488 | 0.5856 |
