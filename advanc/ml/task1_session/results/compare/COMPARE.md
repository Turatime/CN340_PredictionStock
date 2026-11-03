# ADVANC session close: interval and feature comparison

Written by `compare.py`. Every setting in a study is scored on the same val and test days. `test_vs_naive` < 1 = better than naive (naive = last price, minus the dividend on an XD day). `dm_p` = one-sided Diebold-Mariano p-value vs naive on test.

## Study A (20 test days), morning round

| interval | groups | train_days | model | n_features | val_rmse | val_naive | test_rmse | test_naive | test_vs_naive | dm_p | test_exact_hit | checks_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1m | base+detail+market+world | 26.0000 | ANN | 3.0000 | 3.7350 | 3.7417 | 2.5311 | 2.5298 | 1.0005 | 0.7253 | 0.1000 | O1, S1 |
| 5m | base+detail+market+world | 279.0000 | HistGB | 8.0000 | 3.6286 | 3.7417 | 2.6583 | 2.5298 | 1.0508 | 0.7286 | 0.1500 | S1 |
| 15m | base+detail+market+world | 175.0000 | HistGB | 7.0000 | 3.5819 | 3.7417 | 3.1619 | 2.5298 | 1.2498 | 0.9906 | 0.1500 | S1 |
| 30m | base+detail+market+world | 397.0000 | HistGB | 16.0000 | 3.5625 | 3.7417 | 2.9994 | 2.5298 | 1.1856 | 0.9434 | 0.2500 | S1 |
| 1h | base+detail+market+world | 621.0000 | HistGB | 6.0000 | 3.5045 | 3.7417 | 2.9671 | 2.5298 | 1.1728 | 0.9722 | 0.1500 | S1 |


## Study A (20 test days), afternoon round

| interval | groups | train_days | model | n_features | val_rmse | val_naive | test_rmse | test_naive | test_vs_naive | dm_p | test_exact_hit | checks_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1m | base+detail+market+world | 27.0000 | RandomForest | 9.0000 | 1.8956 | 1.9875 | 1.4878 | 1.4663 | 1.0147 | 0.5799 | 0.2000 | S1 |
| 5m | base+detail+market+world | 280.0000 | HistGB | 14.0000 | 1.9357 | 1.9875 | 1.6098 | 1.4663 | 1.0979 | 0.8590 | 0.1500 | O1, S1 |
| 15m | base+detail+market+world | 176.0000 | HistGB | 8.0000 | 1.8067 | 1.9875 | 1.7834 | 1.4663 | 1.2163 | 0.9917 | 0.1500 | S1 |
| 30m | base+detail+market+world | 398.0000 | HistGB | 12.0000 | 1.8535 | 1.9875 | 1.4245 | 1.4663 | 0.9715 | 0.3643 | 0.2000 | O1, S1 |
| 1h | base+detail+market+world | 621.0000 | HistGB | 11.0000 | 1.7656 | 1.9875 | 1.3713 | 1.4663 | 0.9352 | 0.2178 | 0.2000 | S1 |


## Study B (60 test days), morning round

| interval | groups | train_days | model | n_features | val_rmse | val_naive | test_rmse | test_naive | test_vs_naive | dm_p | test_exact_hit | checks_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5m | base+detail+market+world | 199.0000 | Ridge | 5.0000 | 3.6205 | 3.6606 | 3.0410 | 2.9696 | 1.0241 | 0.8004 | 0.1167 | O1, S1 |
| 15m | base+detail+market+world | 95.0000 | RandomForest | 6.0000 | 3.6215 | 3.6606 | 3.0352 | 2.9696 | 1.0221 | 0.7788 | 0.1167 | O1, S1 |
| 30m | base+detail+market+world | 317.0000 | Ridge | 6.0000 | 3.6188 | 3.6606 | 2.9982 | 2.9696 | 1.0096 | 0.6834 | 0.0667 | O1, S1 |
| 1h | base+detail+market+world | 541.0000 | Ridge | 4.0000 | 3.6226 | 3.6606 | 3.0086 | 2.9696 | 1.0132 | 0.7048 | 0.1167 | O1, S1 |
| 1h | base | 543.0000 | Ridge | 4.0000 | 3.6172 | 3.6606 | 3.0127 | 2.9696 | 1.0145 | 0.7160 | 0.1167 | O1, S1 |
| 1h | base+detail | 543.0000 | RandomForest | 5.0000 | 3.5993 | 3.6606 | 2.9947 | 2.9696 | 1.0085 | 0.5696 | 0.1000 | O1, S1 |
| 1h | base+market | 541.0000 | Ridge | 7.0000 | 3.6220 | 3.6606 | 2.9978 | 2.9696 | 1.0095 | 0.6424 | 0.1167 | O1, S1 |
| 1h | base+world | 543.0000 | Ridge | 4.0000 | 3.6257 | 3.6606 | 3.0095 | 2.9696 | 1.0134 | 0.7116 | 0.1333 | O1, S1 |


## Study B (60 test days), afternoon round

| interval | groups | train_days | model | n_features | val_rmse | val_naive | test_rmse | test_naive | test_vs_naive | dm_p | test_exact_hit | checks_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5m | base+detail+market+world | 200.0000 | HistGB | 5.0000 | 2.3203 | 2.3735 | 1.6463 | 1.6228 | 1.0145 | 0.5931 | 0.2167 | S1 |
| 15m | base+detail+market+world | 96.0000 | Ridge | 9.0000 | 2.3714 | 2.3735 | 1.6344 | 1.6228 | 1.0072 | 0.9861 | 0.1833 | O1, S1 |
| 30m | base+detail+market+world | 318.0000 | HistGB | 8.0000 | 2.3237 | 2.3735 | 1.5136 | 1.6228 | 0.9327 | 0.1404 | 0.2667 | O1, S1 |
| 1h | base+detail+market+world | 541.0000 | Ridge | 7.0000 | 2.3708 | 2.3735 | 1.5904 | 1.6228 | 0.9800 | 0.0060 | 0.1833 | O1 |
| 1h | base | 543.0000 | Ridge | 10.0000 | 2.3720 | 2.3735 | 1.5891 | 1.6228 | 0.9792 | 0.0065 | 0.1833 | O1 |
| 1h | base+detail | 543.0000 | RandomForest | 6.0000 | 2.3558 | 2.3735 | 1.5608 | 1.6228 | 0.9618 | 0.0631 | 0.1333 | L1, O1, S1 |
| 1h | base+market | 541.0000 | ANN | 5.0000 | 2.3728 | 2.3735 | 1.6241 | 1.6228 | 1.0008 | 0.9417 | 0.1833 | O1, S1 |
| 1h | base+world | 543.0000 | ANN | 8.0000 | 2.3671 | 2.3735 | 1.6181 | 1.6228 | 0.9971 | 0.0160 | 0.1833 | O1 |


**Pick for the morning round (lowest val RMSE in study B):** 1h base+detail RandomForest, val 3.599 vs naive 3.661

**Pick for the afternoon round (lowest val RMSE in study B):** 5m base+detail+market+world HistGB, val 2.320 vs naive 2.373
