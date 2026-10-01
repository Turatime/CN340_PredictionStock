# Task 4 Strategy Comparison Report
Generated on: 2026-10-02 01:45:46

## 1. Executive Verdict
| Ticker | Recommended Strategy | Protocol Status | Note |
| :--- | :--- | :--- | :--- |
| **ADVANC** | `current` | **EXPLORATORY_ONLY** | Exploratory run: --untouched-test flag not declared. |
| **KBANK** | `current` | **EXPLORATORY_ONLY** | Exploratory run: --untouched-test flag not declared. |

## 2. Performance Comparison Table

| Ticker   | Strategy   |   Total_Return_% |   Sharpe_Ratio |   Max_Drawdown_% |   Days_In_Market |   Exposure_% |   Win_Rate_% |   Total_Days |
|:---------|:-----------|-----------------:|---------------:|-----------------:|-----------------:|-------------:|-------------:|-------------:|
| ADVANC   | current    |          1.47333 |      0.234257  |         -2.56766 |               10 |      1.54083 |      50      |          649 |
| ADVANC   | t1-only    |        -33.0243  |     -1.73094   |        -33.6575  |              101 |     15.5624  |      35.6436 |          649 |
| ADVANC   | t2-only    |         -4.83372 |     -0.409083  |        -12.4172  |               36 |      5.547   |      41.6667 |          649 |
| ADVANC   | ploy-v2    |         -1.39554 |     -0.314299  |         -3.38136 |               26 |      4.00616 |      46.1538 |          649 |
| KBANK    | current    |         -6.90054 |     -1.34869   |         -6.90054 |               12 |      1.849   |      41.6667 |          649 |
| KBANK    | t1-only    |        -37.005   |     -1.91039   |        -42.6842  |              157 |     24.1911  |      36.9427 |          649 |
| KBANK    | t2-only    |         -1.04116 |     -0.0644513 |         -8.05655 |               36 |      5.547   |      52.7778 |          649 |
| KBANK    | ploy-v2    |         -4.19171 |     -1.17845   |         -4.19171 |               26 |      4.00616 |      42.3077 |          649 |

> Note: Status `EXPLORATORY_ONLY` cannot be used to deploy live changes. Decisions must be executed after 2026-10-28 window settle.