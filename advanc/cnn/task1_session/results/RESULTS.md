# ADVANC CNN, Task 1 afternoon round: 1m vs 5m

Written by `run.py`. Val and test are scored at 12:30 only (base = morning close). Common days with both 1m and 5m: 67. Seeds averaged: [0, 1, 2].

- train (cnn_1m, cnn_5m): 2026-07-20..2026-09-09 (35 days)
- cnn_5m_long train: 2025-06-30..2026-09-09 (290 days)
- val: 2026-09-10..2026-09-25 (12 days)
- test: 2026-09-28..2026-10-28 (20 days)

| model | interval | train_days | train_images | val_rmse | test_rmse | test_vs_naive | dm_p | test_exact_hit |
|---|---|---|---|---|---|---|---|---|
| cnn_1m | 1m | 35.0000 | 875.0000 | 2.1272 | 1.6341 | 1.1144 | 0.8938 | 0.1500 |
| cnn_5m | 5m | 35.0000 | 875.0000 | 2.2634 | 1.4818 | 1.0106 | 0.5848 | 0.2000 |
| cnn_5m_long | 5m | 290.0000 | 7250.0000 | 2.0774 | 1.4905 | 1.0165 | 0.5905 | 0.1000 |
| ml_ensemble | 30m | nan | nan | nan | 1.4219 | 0.9697 | 0.2827 | 0.2500 |
| naive |  | nan | nan | 2.3452 | 1.4663 | 1.0000 | nan | 0.2000 |

| check | passed | detail |
|---|---|---|
| L1 images rebuilt from only the bars available at t are identical (1m) | yes | 10 sampled images; mismatches: none |
| L1 images rebuilt from only the bars available at t are identical (5m) | yes | 10 sampled images; mismatches: none |
| morning close from 5m equals 1m on test days | yes | |
