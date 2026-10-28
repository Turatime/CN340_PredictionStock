# ADVANC Task 1 session close: results

Written by `run.py`. RMSE in baht. `test_vs_naive` < 1 = better than naive. `test_exact_hit` = forecast rounded to the SET tick equals the real price.

- morning: send **naive** (no setting beat naive on test in either study; every model fails O1)
- afternoon: send **model**

### `morning | 1h | base+detail`: forecast the next morning close (12:30); sent before 09:30

train 543 days 2024-01-31..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28

| model | train_rmse | val_rmse | test_rmse | test_vs_naive | test_mae | test_exact_hit | test_dir_acc |
|---|---|---|---|---|---|---|---|
| Ridge | 3.5036 | 3.6115 | 3.0123 | 1.0144 | 2.4975 | 0.1333 | 0.4821 |
| RandomForest | 3.3826 | 3.5993 | 2.9947 | 1.0085 | 2.4266 | 0.1000 | 0.4643 |
| HistGB | 3.2659 | 3.7530 | 3.0285 | 1.0198 | 2.4219 | 0.1333 | 0.5000 |
| ANN | 3.5309 | 3.6590 | 2.9680 | 0.9995 | 2.4547 | 0.0833 | 0.5536 |
| naive | 3.5324 | 3.6606 | 2.9696 | 1.0000 | 2.4552 | 0.0833 | nan |
| naive_raw | 3.6852 | 3.6606 | 3.1885 | 1.0737 | 2.6000 | 0.0667 | 0.0000 |
| drift | 3.5140 | 3.6194 | 3.0221 | 1.0177 | 2.5073 | 0.1167 | 0.4821 |

- chosen on val: **RandomForest** {'max_depth': 3, 'min_samples_leaf': 50, 'max_features': 'sqrt'}
- features (5): d_vwap_dist, rsi_14, pre_close_ret, dow, dist_high_20
- Diebold-Mariano vs naive on test: stat 0.176, one-sided p = 0.570
- checks passed: 6/8 (failed: O1, S1)

### `afternoon | 30m | base+detail+market+world`: forecast the day close from the morning close (12:30)

train 318 days 2025-01-02..2026-04-29 | val 60 days 2026-04-30..2026-07-30 | test 60 days 2026-07-31..2026-10-28

| model | train_rmse | val_rmse | test_rmse | test_vs_naive | test_mae | test_exact_hit | test_dir_acc |
|---|---|---|---|---|---|---|---|
| Ridge | 2.2348 | 2.3653 | 1.6074 | 0.9905 | 1.2940 | 0.1833 | 0.6531 |
| RandomForest | 2.1676 | 2.3242 | 1.5520 | 0.9564 | 1.2718 | 0.1833 | 0.6939 |
| HistGB | 1.9422 | 2.3237 | 1.5136 | 0.9327 | 1.2201 | 0.2667 | 0.6531 |
| ANN | 2.2417 | 2.3687 | 1.6106 | 0.9925 | 1.2936 | 0.1833 | 0.6735 |
| naive | 2.2403 | 2.3735 | 1.6228 | 1.0000 | 1.3000 | 0.1833 | nan |
| naive_raw | 2.2403 | 2.3735 | 1.6228 | 1.0000 | 1.3000 | 0.1833 | nan |
| drift | 2.2402 | 2.3730 | 1.6149 | 0.9952 | 1.2974 | 0.1833 | 0.6735 |

- chosen on val: **HistGB** {'learning_rate': 0.02, 'max_depth': 2, 'min_samples_leaf': 50, 'l2_regularization': 1.0}
- features (8): h_aft_ret, h_vola_20, h_ma_dist_20, morn_vol_ratio, last30_ret, m_rv, mkt_morn_ret_today, nk_since
- Diebold-Mariano vs naive on test: stat -1.089, one-sided p = 0.140
- checks passed: 6/8 (failed: O1, S1)
