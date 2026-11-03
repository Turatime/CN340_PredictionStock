# Checks: afternoon round

| Check | Passed | Detail |
|---|---|---|
| L1 features rebuilt from only the bars available at forecast time are identical | yes | 15 sampled rows; mismatches: none |
| L2 target is the real price of the target session | yes | y_price = close * (1 + y_ret_bps / 10^4) on every row |
| L3 split is chronological and days do not overlap | yes | train 27 days 2026-07-20..2026-08-28 | val 20 days 2026-08-31..2026-09-25 | test 20 days 2026-09-28..2026-10-28 |
| L4 feature selection and tuning used train days only | yes | selection days 20, tuning days 27, train days 27 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: h_vola_20=0.493, m_rv=0.311, mkt_morn_ret_today=0.305 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 1.18e+01 to 1.58e+02 (ratio 13x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +2.5% / val +4.4%; RandomForest train +2.3% / val +4.6%; HistGB train +2.4% / val +4.5%; ANN train +0.1% / val +0.7%; flagged: none |
| S1 chosen model (RandomForest) beats naive on test with DM one-sided p < 0.05 | NO | DM stat 0.205, p 0.580, n 20 test days |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | -0.0000 | 0.0000 | 1.0000 |
| val | -0.0419 | 0.8228 | 1.1616 |
| test | -0.1090 | 1.3434 | 1.2109 |
