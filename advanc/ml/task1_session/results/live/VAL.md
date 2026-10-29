# ADVANC Task 1 finalists on val (2026-04-29 < day <= 2026-10-28)

Written by `finalists.py`. `val_ratio` = RMSE / naive RMSE. `boot` = 90% bootstrap interval. `luck_p` = share of random reshuffles of the same moves that do as well.

## morning round

| finalist | days | val_ratio | dm_p | boot_lo | boot_hi | luck_p | days_moved |
|---|---|---|---|---|---|---|---|
| RandomForest | 120 | 0.9894 | 0.2785 | 0.9629 | 1.0193 | 0.0940 | 40 |
| Average | 120 | 0.9898 | 0.3032 | 0.9606 | 1.0242 | 0.0645 | 62 |
| Logit | 120 | 0.9928 | 0.3705 | 0.9612 | 1.0295 | 0.0755 | 58 |
| HistGB | 120 | 1.0096 | 0.6519 | 0.9713 | 1.0528 | 0.2090 | 72 |
| CNN | 120 | 1.0162 | 0.7810 | 0.9823 | 1.0534 | 0.3305 | 55 |

**morning: ml (RandomForest)**, val 0.989

## afternoon round

| finalist | days | val_ratio | dm_p | boot_lo | boot_hi | luck_p | days_moved |
|---|---|---|---|---|---|---|---|
| Logit | 120 | 0.9693 | 0.1936 | 0.9169 | 1.0250 | 0.0015 | 19 |
| HistGB | 120 | 0.9734 | 0.1247 | 0.9410 | 1.0102 | 0.0095 | 18 |
| Average | 120 | 0.9734 | 0.1209 | 0.9411 | 1.0088 | 0.0040 | 10 |
| RandomForest | 120 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| CNN | 120 | 1.0588 | 0.9980 | 1.0277 | 1.0972 | 0.9815 | 23 |

**afternoon: ml (Logit)**, val 0.969
