# Checks, ADVANC 5m

| Check | Passed | Detail |
|---|---|---|
| L1 features only use bars closed by prediction time | yes | 25 random rows rebuilt from truncated data; mismatches: none |
| L2 target is t+15 min in the same session (no lunch/overnight crossing) | yes | exact horizon=True, same day=True, no lunch crossing=True |
| L3 split is chronological and days do not overlap | yes | train 2026-06-30 to 2026-10-09 (71 days) | val 2026-10-12 to 2026-10-19 (4 days) | test 2026-10-20 to 2026-10-26 (4 days) |
| L4 feature selection and tuning used train days only | yes | selection days 71, tuning days 71, train days 71 |
| L5 no feature correlates with the target above 0.5 | yes | highest |corr| on train: close_loc_15m=0.376, sma_gap_15m=0.270, ret_1bar=0.265 |
| N1 StandardScaler fitted on train only (Ridge/ANN) | yes | scaler mean/scale equal train stats: True; raw feature std ranges 2.94e-03 to 9.61e+00 (ratio 3276x) |
| O1 skill over naive on train minus skill on val <= 10% and val skill > 0 | yes | Ridge train +7.2% / val +8.1%; RandomForest train +8.9% / val +9.5%; HistGB train +9.7% / val +8.6%; ANN train +7.9% / val +8.7%; flagged: none |

Standardized features per split (scaler fitted on train):

| split | mean_of_means | max_abs_mean | mean_std |
|---|---|---|---|
| train | 0.0000 | 0.0000 | 1.0000 |
| val | -0.0138 | 0.3226 | 0.9555 |
| test | 0.0690 | 0.2131 | 0.9606 |
