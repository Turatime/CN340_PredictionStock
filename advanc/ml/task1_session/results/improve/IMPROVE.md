# ADVANC session close: improving the chosen models

Written by `improve.py`. Walk-forward, refit every 5 days. Val = 120 days, test = last 60 days (same test days as compare.py). Ratios < 1 beat naive. `dm_p` = one-sided Diebold-Mariano p-value vs naive on test.

## morning round (1h)

- `chosen` (5): d_vwap_dist, rsi_14, pre_close_ret, dow, dist_high_20
- `reselect` (11): vol_ratio, vola_20, ma_dist_5, ma_dist_20, dow, d_vwap_dist, mkt_ret_5d, rel_ret_1d, spx_ovn, thb_ovn, hsi_ovn

| features | variant | shrunk | lambda | val_vs_naive | test_vs_naive | test_rmse | test_naive | dm_p | test_exact_hit |
|---|---|---|---|---|---|---|---|---|---|
| reselect | volscale | True | 1.0000 | 0.9587 | 1.0070 | 2.9905 | 2.9696 | 0.5686 | 0.1333 |
| reselect | volscale | False | 1.0000 | 0.9587 | 1.0070 | 2.9905 | 2.9696 | 0.5686 | 0.1333 |
| reselect | ens | False | 1.0000 | 0.9592 | 1.0286 | 3.0546 | 2.9696 | 0.7380 | 0.1333 |
| reselect | ens | True | 1.0000 | 0.9592 | 1.0286 | 3.0546 | 2.9696 | 0.7380 | 0.1333 |
| reselect | recency | True | 1.0000 | 0.9604 | 1.0304 | 3.0598 | 2.9696 | 0.7621 | 0.1167 |
| reselect | recency | False | 1.0000 | 0.9604 | 1.0304 | 3.0598 | 2.9696 | 0.7621 | 0.1167 |
| reselect | huber | True | 1.0000 | 0.9697 | 1.0056 | 2.9862 | 2.9696 | 0.5598 | 0.0833 |
| reselect | huber | False | 1.0000 | 0.9697 | 1.0056 | 2.9862 | 2.9696 | 0.5598 | 0.0833 |
| reselect | single | False | 1.0000 | 0.9749 | 1.0156 | 3.0159 | 2.9696 | 0.6665 | 0.1000 |
| reselect | single | True | 1.0000 | 0.9749 | 1.0156 | 3.0159 | 2.9696 | 0.6665 | 0.1000 |
| chosen | huber | True | 0.5000 | 0.9952 | 0.9866 | 2.9297 | 2.9696 | 0.2579 | 0.1000 |
| chosen | single | True | 0.5000 | 0.9961 | 0.9870 | 2.9310 | 2.9696 | 0.2929 | 0.0667 |
| chosen | volscale | True | 0.2500 | 0.9966 | 0.9911 | 2.9431 | 2.9696 | 0.1853 | 0.0833 |
| chosen | ens | True | 0.5000 | 0.9970 | 0.9865 | 2.9296 | 2.9696 | 0.2734 | 0.0667 |
| chosen | huber | False | 1.0000 | 0.9978 | 0.9956 | 2.9566 | 2.9696 | 0.4566 | 0.0833 |
| chosen | recency | True | 0.2500 | 0.9982 | 0.9919 | 2.9456 | 2.9696 | 0.2120 | 0.0833 |
| chosen | single | False | 1.0000 | 1.0019 | 1.0018 | 2.9750 | 2.9696 | 0.5157 | 0.0833 |
| chosen | ens | False | 1.0000 | 1.0034 | 0.9988 | 2.9661 | 2.9696 | 0.4893 | 0.1167 |
| chosen | recency | False | 1.0000 | 1.0071 | 1.0009 | 2.9723 | 2.9696 | 0.5096 | 0.1167 |
| chosen | volscale | False | 1.0000 | 1.0114 | 0.9950 | 2.9548 | 2.9696 | 0.4480 | 0.1167 |

**Best on val:** reselect / volscale / shrunk (lambda 1.00): val 0.959, test 1.007 of naive, DM p 0.569

## afternoon round (30m)

- `chosen` (8): h_aft_ret, h_vola_20, h_ma_dist_20, morn_vol_ratio, last30_ret, m_rv, mkt_morn_ret_today, nk_since
- `reselect` (16): last_bar_ret, h_gap, hsi_since, dow, mkt_morn_ret_today, rel_morn, h_vol_ratio, h_rsi_14, h_vola_20, mkt_morn_oc, m_imb, h_ret_20d, es_since, morn_oc, h_ret_1d, morn_range

| features | variant | shrunk | lambda | val_vs_naive | test_vs_naive | test_rmse | test_naive | dm_p | test_exact_hit |
|---|---|---|---|---|---|---|---|---|---|
| chosen | volscale | True | 1.0000 | 0.9696 | 0.9343 | 1.5161 | 1.6228 | 0.0181 | 0.2000 |
| chosen | volscale | False | 1.0000 | 0.9696 | 0.9343 | 1.5161 | 1.6228 | 0.0181 | 0.2000 |
| chosen | recency | True | 1.0000 | 0.9742 | 0.9282 | 1.5062 | 1.6228 | 0.0469 | 0.1833 |
| chosen | recency | False | 1.0000 | 0.9742 | 0.9282 | 1.5062 | 1.6228 | 0.0469 | 0.1833 |
| chosen | ens | False | 1.0000 | 0.9776 | 0.9246 | 1.5004 | 1.6228 | 0.0399 | 0.1833 |
| chosen | ens | True | 1.0000 | 0.9776 | 0.9246 | 1.5004 | 1.6228 | 0.0399 | 0.1833 |
| chosen | single | False | 1.0000 | 0.9791 | 0.9299 | 1.5090 | 1.6228 | 0.1455 | 0.2333 |
| chosen | single | True | 1.0000 | 0.9791 | 0.9299 | 1.5090 | 1.6228 | 0.1455 | 0.2333 |
| chosen | huber | False | 1.0000 | 0.9877 | 0.9349 | 1.5170 | 1.6228 | 0.0192 | 0.2167 |
| chosen | huber | True | 1.0000 | 0.9877 | 0.9349 | 1.5170 | 1.6228 | 0.0192 | 0.2167 |
| reselect | single | True | 0.7500 | 0.9888 | 0.9695 | 1.5732 | 1.6228 | 0.1721 | 0.2667 |
| reselect | single | False | 1.0000 | 0.9919 | 0.9761 | 1.5840 | 1.6228 | 0.2888 | 0.2500 |
| reselect | volscale | True | 0.7500 | 0.9936 | 0.9598 | 1.5575 | 1.6228 | 0.0237 | 0.1833 |
| reselect | volscale | False | 1.0000 | 0.9939 | 0.9509 | 1.5430 | 1.6228 | 0.0339 | 0.2500 |
| reselect | ens | True | 0.7500 | 0.9948 | 0.9594 | 1.5569 | 1.6228 | 0.0462 | 0.2333 |
| reselect | recency | True | 0.7500 | 0.9951 | 0.9564 | 1.5520 | 1.6228 | 0.0564 | 0.2333 |
| reselect | ens | False | 1.0000 | 0.9953 | 0.9527 | 1.5461 | 1.6228 | 0.0699 | 0.2833 |
| reselect | recency | False | 1.0000 | 0.9962 | 0.9492 | 1.5403 | 1.6228 | 0.0817 | 0.3000 |
| reselect | huber | True | 0.5000 | 0.9985 | 0.9574 | 1.5535 | 1.6228 | 0.0086 | 0.1833 |
| reselect | huber | False | 1.0000 | 1.0004 | 0.9279 | 1.5058 | 1.6228 | 0.0210 | 0.3167 |

**Best on val:** chosen / volscale / shrunk (lambda 1.00): val 0.970, test 0.934 of naive, DM p 0.018
