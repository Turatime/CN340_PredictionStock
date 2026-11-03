# Checks, ADVANC 1m

| Check | Passed | Detail |
|---|---|---|
| L1 features only use bars closed by prediction time | yes | 25 random rows rebuilt from truncated data; mismatches: none |
| L2 target is t+15 min in the same session (no lunch/overnight crossing) | yes | exact horizon=True, same day=True, no lunch crossing=True |
| L3 split is chronological and days do not overlap | yes | train 2026-09-29 to 2026-10-09 (9 days) | val 2026-10-12 to 2026-10-19 (4 days) | test 2026-10-20 to 2026-10-26 (4 days) |
| L4 feature selection and tuning used train days only | yes | selection days 9, tuning days 9, train days 9 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: sma_gap_15m=0.415, close_loc_15m=0.397, rsi_14=0.392 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 1.72e-03 to 8.06e+00 (ratio 4700x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +5.4% / val +4.1%; RandomForest train +12.5% / val +7.6%; HistGB train +16.8% / val +7.8%; ANN train +11.5% / val +7.7%; flagged: none |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | 0.1766 | 0.7566 | 1.1891 |
| test | 0.1171 | 0.4033 | 0.9860 |
