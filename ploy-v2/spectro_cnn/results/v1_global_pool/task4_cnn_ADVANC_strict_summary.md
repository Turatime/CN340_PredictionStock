# Task 4 with CNN predictions -- ADVANC (strict split)

Same rules as the ML branch: costs = commission + VAT + half-tick spread; strategy chosen on val by net return, applied once to test. Chosen strategy marked with *.


## ADVANC -- Long only

| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |
|---|---|---|---|---|---|---|---|---|---|
| Buy & Hold | val | 1 | 138 | 100.0% | +3.06% | **+2.30%** | 0.73% | 0.29 | -13.11% |
| Buy & Hold | test | 1 | 204 | 100.0% | +28.03% | **+27.19%** | 0.66% | 1.53 | -10.53% |
| No trade | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| No trade | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task1 return-sized | val | 12 | 103 | 25.0% | +9.80% | **+4.88%** | 4.59% | 0.60 | -10.15% |
| Task1 return-sized | test | 8 | 141 | 25.0% | +19.79% | **+15.77%** | 3.41% | 1.39 | -6.73% |
| Task2 confidence-sized | val | 1 | 116 | 100.0% | +0.41% | **+0.20%** | 0.21% | 0.32 | -0.65% |
| Task2 confidence-sized | test | 1 | 156 | 100.0% | +0.44% | **+0.21%** | 0.24% | 0.35 | -0.55% |
| *Task1 hurdle (0.50xcap) | val | 2 | 69 | 50.0% | +11.27% | **+9.62%** | 1.50% | 0.99 | -10.09% |
| *Task1 hurdle (0.50xcap) | test | 4 | 84 | 75.0% | +20.34% | **+17.16%** | 2.68% | 1.39 | -6.90% |
| Task2 hurdle (|signal|>=0.00) | val | 1 | 116 | 100.0% | +5.27% | **+4.49%** | 0.74% | 0.46 | -13.11% |
| Task2 hurdle (|signal|>=0.00) | test | 1 | 156 | 100.0% | +14.06% | **+13.33%** | 0.64% | 0.92 | -10.53% |

## ADVANC -- Long + Short

| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |
|---|---|---|---|---|---|---|---|---|---|
| Buy & Hold | val | 1 | 138 | 100.0% | +3.06% | **+2.30%** | 0.73% | 0.29 | -13.11% |
| Buy & Hold | test | 1 | 204 | 100.0% | +28.03% | **+27.19%** | 0.66% | 1.53 | -10.53% |
| No trade | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| No trade | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task1 return-sized | val | 24 | 138 | 25.0% | +11.54% | **+4.94%** | 6.10% | 0.59 | -10.15% |
| Task1 return-sized | test | 15 | 204 | 20.0% | +18.52% | **+13.02%** | 4.75% | 1.12 | -9.11% |
| Task2 confidence-sized | val | 2 | 138 | 50.0% | +0.45% | **+0.17%** | 0.28% | 0.27 | -0.65% |
| Task2 confidence-sized | test | 2 | 204 | 50.0% | +0.26% | **-0.02%** | 0.27% | -0.03 | -0.55% |
| *Task1 hurdle (0.50xcap) | val | 7 | 79 | 42.9% | +13.29% | **+7.57%** | 5.19% | 0.76 | -10.09% |
| *Task1 hurdle (0.50xcap) | test | 8 | 109 | 50.0% | +21.00% | **+14.92%** | 5.15% | 1.16 | -6.90% |
| Task2 hurdle (|signal|>=0.00) | val | 2 | 138 | 100.0% | +7.06% | **+5.48%** | 1.48% | 0.51 | -13.11% |
| Task2 hurdle (|signal|>=0.00) | test | 2 | 204 | 50.0% | +0.93% | **-0.39%** | 1.32% | 0.08 | -12.14% |

## Side by side on TEST (strategy chosen on val)

| Mode | ML branch: strategy | ML net | CNN branch: strategy | CNN net | Buy & Hold net |
|---|---|---|---|---|---|
| Long only | Task1 hurdle (1.00xcap) | -8.43% | Task1 hurdle (0.50xcap) | +17.16% | +27.19% |
| Long + Short | Task1 hurdle (1.00xcap) | -6.83% | Task1 hurdle (0.50xcap) | +14.92% | +27.19% |
