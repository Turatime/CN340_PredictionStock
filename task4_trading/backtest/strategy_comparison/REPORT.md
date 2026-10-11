# Task 4 Strategy Comparison Report
Generated on: 2026-10-11 23:58:23

## 1. Executive Verdict
| Ticker | Recommended Strategy | Protocol Status | Note |
| :--- | :--- | :--- | :--- |
| **ADVANC** | `current` | **EXPLORATORY_ONLY** | Exploratory run: --untouched-test flag not declared. |
| **KBANK** | `current` | **EXPLORATORY_ONLY** | Exploratory run: --untouched-test flag not declared. |

## 2. Performance Comparison Table

| Ticker   | Strategy   |   Total_Return_% |   Sharpe_Ratio |   Max_Drawdown_% |   Days_In_Market |   Exposure_% |   Win_Rate_% |   Total_Days |
|:---------|:-----------|-----------------:|---------------:|-----------------:|-----------------:|-------------:|-------------:|-------------:|
| ADVANC   | current    |          2.72548 |       0.347865 |         -2.90844 |               13 |      2.02492 |      46.1538 |          642 |
| ADVANC   | t1-only    |        -22.137   |      -0.857658 |        -22.9933  |              121 |     18.8474  |      46.281  |          642 |
| ADVANC   | t2-only    |        -12.5549  |      -0.880931 |        -16.1127  |               44 |      6.85358 |      38.6364 |          642 |
| ADVANC   | ploy-v2    |         -1.72539 |      -0.288232 |         -4.12318 |               27 |      4.20561 |      44.4444 |          642 |
| KBANK    | current    |         -3.47429 |      -0.618469 |         -4.45561 |                7 |      1.09034 |      28.5714 |          642 |
| KBANK    | t1-only    |        -48.1866  |      -2.82186  |        -48.9305  |              144 |     22.4299  |      36.8056 |          642 |
| KBANK    | t2-only    |          5.982   |       0.421292 |         -5.09087 |               19 |      2.9595  |      47.3684 |          642 |
| KBANK    | ploy-v2    |         -3.14209 |      -1.15373  |         -3.1433  |               24 |      3.73832 |      37.5    |          642 |

> Note: Status `EXPLORATORY_ONLY` cannot be used to deploy live changes. Decisions must be executed after 2026-10-28 window settle.