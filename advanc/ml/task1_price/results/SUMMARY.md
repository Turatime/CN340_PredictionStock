# ADVANC ML Task 1 results

### 1m

Split: train 2026-09-29 to 2026-10-09 (9 days) | val 2026-10-12 to 2026-10-19 (4 days) | test 2026-10-20 to 2026-10-26 (4 days)

Features (6, chosen by backward selection): `ret_1bar`, `ret_15m`, `rsi_14`, `signed_vol_15m`, `gap`, `prev_day_ret`

| model | train_rmse | val_rmse | test_rmse | test_mae | test_dir_acc | test_vs_naive |
|---|---|---|---|---|---|---|
| Ridge | 0.7708 | 0.8837 | 0.8264 | 0.6127 | 0.8609 | 0.9364 |
| RandomForest | 0.7132 | 0.8516 | 0.7650 | 0.6314 | 0.8713 | 0.8670 |
| HistGB | 0.6781 | 0.8497 | 0.7665 | 0.6278 | 0.8730 | 0.8686 |
| ANN | 0.7209 | 0.8510 | 0.7757 | 0.6217 | 0.8574 | 0.8790 |
| naive | 0.8150 | 0.9220 | 0.8824 | 0.6102 | nan | 1.0000 |
| drift | 0.8148 | 0.9226 | 0.8823 | 0.6109 | 0.5478 | 0.9998 |

Picked on val: **HistGB**. Checks: L1 pass, L2 pass, L3 pass, L4 pass, L5 pass, N1 pass, O1 pass

### 5m

Split: train 2026-06-30 to 2026-10-09 (71 days) | val 2026-10-12 to 2026-10-19 (4 days) | test 2026-10-20 to 2026-10-26 (4 days)

Features (8, chosen by forward selection): `close_loc_15m`, `signed_vol_15m`, `day_ret`, `vol_rel_15m`, `ret_15m`, `rsi_14`, `is_afternoon`, `ret_60m`

| model | train_rmse | val_rmse | test_rmse | test_mae | test_dir_acc | test_vs_naive |
|---|---|---|---|---|---|---|
| Ridge | 0.7794 | 0.8341 | 0.8189 | 0.6506 | 0.8455 | 0.8732 |
| RandomForest | 0.7649 | 0.8211 | 0.7934 | 0.6421 | 0.8618 | 0.8459 |
| HistGB | 0.7578 | 0.8293 | 0.7979 | 0.6390 | 0.8618 | 0.8507 |
| ANN | 0.7729 | 0.8287 | 0.8034 | 0.6427 | 0.8455 | 0.8566 |
| naive | 0.8395 | 0.9078 | 0.9379 | 0.6667 | nan | 1.0000 |
| drift | 0.8395 | 0.9080 | 0.9384 | 0.6690 | 0.4715 | 1.0006 |

Picked on val: **RandomForest**. Checks: L1 pass, L2 pass, L3 pass, L4 pass, L5 pass, N1 pass, O1 pass

### 1m vs 5m on the same timestamps (every 5 minutes)

| interval | model | test_rmse | val_rmse | test_naive_rmse | val_naive_rmse | test_vs_naive | val_vs_naive | main |
|---|---|---|---|---|---|---|---|---|
| 1m | HistGB | 0.7954 | 0.8351 | 0.9379 | 0.9078 | 0.8481 | 0.9199 | False |
| 5m | RandomForest | 0.7934 | 0.8211 | 0.9379 | 0.9078 | 0.8459 | 0.9045 | True |

Main interval (lower val RMSE): **5m**

### 5m with features from the other interval

| model | setting | n_features | cross_added | params | val_rmse | test_rmse |
|---|---|---|---|---|---|---|
| RandomForest | without cross | 8 | - | max_depth=3, min_samples_leaf=100, max_features=1.0 | 0.8306 | 0.7936 |
| RandomForest | with all cross | 14 | x1_ret_1bar, x1_rv_5m, x1_rv_15m, x1_zero_vol_frac_15m, x1_close_loc_5m, x1_signed_vol_5m | max_depth=3, min_samples_leaf=50, max_features=sqrt | 0.8273 | 0.8121 |
| RandomForest | with selected cross | 10 | x1_ret_1bar, x1_signed_vol_5m | max_depth=3, min_samples_leaf=50, max_features=sqrt | 0.8332 | 0.8186 |
| RandomForest | naive | 0 | - | - | 0.9078 | 0.9379 |

Split: train 2026-09-28 to 2026-10-09 (10 days) | val 2026-10-12 to 2026-10-19 (4 days) | test 2026-10-20 to 2026-10-26 (4 days)

