# ADVANC session close: forecasting price steps directly

Written by `ticks.py`. Walk-forward like improve.py, same val (120) and test (60) days. Every forecast is a price on the SET grid. `test_days_not_naive` = test days where the forecast differs from naive.

## morning round

| method | val_rmse | test_rmse | val_vs_naive | test_vs_naive | dm_p | val_exact | test_exact | test_days_not_naive |
|---|---|---|---|---|---|---|---|---|
| naive | 4.8558 | 2.9696 | 1.0000 | 1.0000 | nan | 0.1417 | 0.0833 | 0 |
| regression ensemble, rounded | 4.9236 | 2.9467 | 1.0140 | 0.9923 | 0.4203 | 0.1250 | 0.1167 | 38 |
| steps Logit, mean | 4.8513 | 2.9431 | 0.9991 | 0.9911 | 0.4058 | 0.1333 | 0.0833 | 39 |
| steps Logit, mode | 5.7292 | 3.9559 | 1.1799 | 1.3322 | 0.9983 | 0.0667 | 0.1333 | 58 |
| steps RandomForest, mean | 4.8110 | 2.8957 | 0.9908 | 0.9751 | 0.2491 | 0.1000 | 0.1167 | 36 |
| steps RandomForest, mode | 5.3189 | 3.6600 | 1.0954 | 1.2325 | 0.9849 | 0.0667 | 0.1500 | 60 |
| steps HistGB, mean | 4.8618 | 2.9527 | 1.0012 | 0.9943 | 0.4446 | 0.1083 | 0.1167 | 33 |
| steps HistGB, mode | 5.3828 | 3.5160 | 1.1085 | 1.1840 | 0.9711 | 0.0917 | 0.1333 | 55 |
| steps ANN, mean | 4.9002 | 3.0252 | 1.0091 | 1.0187 | 0.7902 | 0.1083 | 0.1167 | 10 |
| steps ANN, mode | 5.2612 | 3.5654 | 1.0835 | 1.2006 | 0.9800 | 0.1083 | 0.1000 | 60 |
| steps ensemble, mean | 4.8524 | 2.9243 | 0.9993 | 0.9848 | 0.3441 | 0.1167 | 0.1333 | 35 |
| steps ensemble, mode | 5.3913 | 3.6187 | 1.1103 | 1.2186 | 0.9802 | 0.0833 | 0.1667 | 58 |

## afternoon round

| method | val_rmse | test_rmse | val_vs_naive | test_vs_naive | dm_p | val_exact | test_exact | test_days_not_naive |
|---|---|---|---|---|---|---|---|---|
| naive | 2.7914 | 1.6228 | 1.0000 | 1.0000 | nan | 0.1333 | 0.1833 | 0 |
| regression ensemble, rounded | 2.6957 | 1.5384 | 0.9657 | 0.9480 | 0.1168 | 0.1583 | 0.2000 | 10 |
| steps Logit, mean | 2.7598 | 1.5599 | 0.9887 | 0.9613 | 0.1794 | 0.1333 | 0.1833 | 8 |
| steps Logit, mode | 2.9496 | 1.5330 | 1.0567 | 0.9447 | 0.2305 | 0.1417 | 0.3000 | 57 |
| steps RandomForest, mean | 2.7914 | 1.6228 | 1.0000 | 1.0000 | 0.5000 | 0.1333 | 0.1833 | 0 |
| steps RandomForest, mode | 2.8446 | 1.6228 | 1.0191 | 1.0000 | 0.5000 | 0.1583 | 0.2500 | 58 |
| steps HistGB, mean | 2.6739 | 1.6176 | 0.9579 | 0.9968 | 0.4783 | 0.1833 | 0.1667 | 25 |
| steps HistGB, mode | 3.0469 | 1.6683 | 1.0915 | 1.0281 | 0.6324 | 0.1000 | 0.2667 | 51 |
| steps ANN, mean | 3.0277 | 1.6279 | 1.0847 | 1.0032 | 0.5377 | 0.1917 | 0.1667 | 22 |
| steps ANN, mode | 3.2391 | 1.8708 | 1.1604 | 1.1529 | 0.9354 | 0.1833 | 0.2667 | 60 |
| steps ensemble, mean | 2.6988 | 1.6228 | 0.9668 | 1.0000 | 0.5000 | 0.1417 | 0.1667 | 4 |
| steps ensemble, mode | 2.9155 | 1.6021 | 1.0445 | 0.9873 | 0.4316 | 0.1333 | 0.2667 | 54 |
