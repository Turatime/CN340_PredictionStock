# ADVANC Task 1 finalists on val (2026-04-29 < day <= 2026-10-28)

Written by `finalists.py`. `val_ratio` = RMSE / naive RMSE. `boot` = 90% bootstrap interval. `luck_p` = share of random reshuffles of the same moves that do as well.

## morning round

| finalist | days | val_ratio | dm_p | boot_lo | boot_hi | luck_p | days_moved |
|---|---|---|---|---|---|---|---|
| RandomForest | 120 | 0.9974 | 0.4465 | 0.9675 | 1.0301 | 0.1995 | 53 |
| Average | 120 | 1.0030 | 0.5518 | 0.9682 | 1.0444 | 0.1495 | 70 |
| HistGB | 120 | 1.0096 | 0.6519 | 0.9713 | 1.0528 | 0.2090 | 72 |
| Logit | 120 | 1.0201 | 0.7147 | 0.9636 | 1.0853 | 0.0960 | 77 |
| CNN | 120 | 1.0266 | 0.9168 | 0.9935 | 1.0643 | 0.8015 | 60 |

**morning: ml (RandomForest)**, val 0.997

## afternoon round

| finalist | days | val_ratio | dm_p | boot_lo | boot_hi | luck_p | days_moved |
|---|---|---|---|---|---|---|---|
| Logit | 118 | 0.9162 | 0.0034 | 0.8819 | 0.9583 | 0.0000 | 37 |
| Average | 118 | 0.9446 | 0.0075 | 0.9149 | 0.9743 | 0.0000 | 17 |
| RandomForest | 118 | 0.9969 | 0.1597 | 0.9909 | 1.0000 | 0.2275 | 1 |
| HistGB | 118 | 1.0111 | 0.7423 | 0.9837 | 1.0428 | 0.3240 | 27 |
| CNN | 118 | 1.0111 | 0.7139 | 0.9824 | 1.0447 | 0.5580 | 23 |

**afternoon: ml (Logit)**, val 0.916
