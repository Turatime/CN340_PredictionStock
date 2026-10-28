# ADVANC Task 1 session close: results

Written by `run.py`. RMSE in baht. `test_vs_naive` < 1 = better than naive. `test_exact_hit` = forecast rounded to the SET tick equals the real price.

### Round `morning`: forecast the next morning close (12:30) from the day close

train 543 days 2024-01-31..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28

| model | train_rmse | val_rmse | test_rmse | test_vs_naive | test_mae | test_exact_hit | test_dir_acc |
|---|---|---|---|---|---|---|---|
| Ridge | 3.6649 | 3.6205 | 3.2371 | 1.0152 | 2.6279 | 0.1333 | 0.4821 |
| RandomForest | 3.5461 | 3.6953 | 3.2352 | 1.0146 | 2.5735 | 0.1500 | 0.5357 |
| HistGB | 3.4041 | 3.8400 | 3.3127 | 1.0390 | 2.6683 | 0.0667 | 0.5536 |
| ANN | 3.6811 | 3.6655 | 3.1832 | 0.9983 | 2.5947 | 0.0667 | 0.6071 |
| naive | 3.6852 | 3.6606 | 3.1885 | 1.0000 | 2.6000 | 0.0667 | nan |
| drift | 3.6774 | 3.6210 | 3.2440 | 1.0174 | 2.6435 | 0.0667 | 0.4821 |

- chosen on val: **Ridge** {'alpha': 10000.0}
- features (6): close_loc, ret_1d, dow, ret_20d, vola_20, ret_5d
- Diebold-Mariano vs naive on test: stat 0.743, one-sided p = 0.770
- checks passed: 6/8 (failed: O1, S1)

### Round `afternoon`: forecast the day close from the morning close (12:30)

train 543 days 2024-01-31..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28

| model | train_rmse | val_rmse | test_rmse | test_vs_naive | test_mae | test_exact_hit | test_dir_acc |
|---|---|---|---|---|---|---|---|
| Ridge | 2.1023 | 2.3682 | 1.5906 | 0.9802 | 1.2857 | 0.1833 | 0.6735 |
| RandomForest | 2.0381 | 2.3645 | 1.5489 | 0.9545 | 1.2561 | 0.1667 | 0.6735 |
| HistGB | 1.9396 | 2.4010 | 1.5491 | 0.9546 | 1.2261 | 0.2500 | 0.6327 |
| ANN | 2.1073 | 2.3704 | 1.6254 | 1.0016 | 1.3047 | 0.1833 | 0.3878 |
| naive | 2.1069 | 2.3735 | 1.6228 | 1.0000 | 1.3000 | 0.1833 | nan |
| drift | 2.1065 | 2.3724 | 1.5960 | 0.9835 | 1.2907 | 0.1833 | 0.6735 |

- chosen on val: **RandomForest** {'max_depth': 3, 'min_samples_leaf': 50, 'max_features': 'sqrt'}
- features (10): h_ret_5d, h_aft_ret, h_range_1d, h_close_loc, h_ma_dist_5, morn_ret_today, morn_oc, morn_loc, morn_vol_ratio, last_hour_ret
- Diebold-Mariano vs naive on test: stat -2.055, one-sided p = 0.022
- checks passed: 7/8 (failed: O1)
