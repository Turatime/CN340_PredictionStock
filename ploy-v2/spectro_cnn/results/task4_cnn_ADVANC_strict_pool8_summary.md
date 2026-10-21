# Task 4 with CNN predictions -- ADVANC (strict split)

Same rules as the ML branch: costs = commission + VAT + half-tick spread; strategy chosen on val by net return, applied once to test. Chosen strategy marked with *.


## ADVANC -- Long only

| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |
|---|---|---|---|---|---|---|---|---|---|
| Buy & Hold | val | 1 | 138 | 100.0% | +3.06% | **+2.30%** | 0.73% | 0.29 | -13.11% |
| Buy & Hold | test | 1 | 204 | 100.0% | +28.03% | **+27.19%** | 0.66% | 1.53 | -10.53% |
| No trade | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| No trade | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task1 return-sized | val | 10 | 114 | 60.0% | +22.23% | **+12.26%** | 8.52% | 1.43 | -7.13% |
| Task1 return-sized | test | 17 | 128 | 35.3% | +30.44% | **+18.13%** | 9.91% | 1.80 | -4.24% |
| Task2 confidence-sized | val | 7 | 93 | 57.1% | +0.77% | **+0.37%** | 0.40% | 0.84 | -0.37% |
| Task2 confidence-sized | test | 13 | 64 | 38.5% | +0.41% | **+0.13%** | 0.28% | 0.45 | -0.20% |
| *Task1 hurdle (0.50xcap) | val | 12 | 59 | 83.3% | +33.85% | **+22.56%** | 8.83% | 2.15 | -6.59% |
| *Task1 hurdle (0.50xcap) | test | 17 | 74 | 52.9% | +22.11% | **+9.32%** | 11.04% | 0.91 | -8.20% |
| Task2 hurdle (|signal|>=0.00) | val | 7 | 93 | 57.1% | +8.20% | **+2.74%** | 5.14% | 0.33 | -12.87% |
| Task2 hurdle (|signal|>=0.00) | test | 13 | 64 | 30.8% | +3.46% | **-4.57%** | 8.05% | -0.38 | -14.84% |

## ADVANC -- Long + Short

| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |
|---|---|---|---|---|---|---|---|---|---|
| Buy & Hold | val | 1 | 138 | 100.0% | +3.06% | **+2.30%** | 0.73% | 0.29 | -13.11% |
| Buy & Hold | test | 1 | 204 | 100.0% | +28.03% | **+27.19%** | 0.66% | 1.53 | -10.53% |
| No trade | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| No trade | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task1 return-sized | val | 21 | 138 | 61.9% | +25.71% | **+13.12%** | 10.56% | 1.50 | -7.17% |
| Task1 return-sized | test | 33 | 204 | 36.4% | +31.24% | **+13.18%** | 14.80% | 1.23 | -5.71% |
| Task2 confidence-sized | val | 14 | 138 | 42.9% | +1.03% | **+0.40%** | 0.63% | 0.84 | -0.50% |
| Task2 confidence-sized | test | 27 | 204 | 29.6% | -0.00% | **-0.68%** | 0.68% | -0.97 | -0.82% |
| *Task1 hurdle (0.50xcap) | val | 13 | 60 | 84.6% | +36.21% | **+23.80%** | 9.58% | 2.24 | -6.59% |
| *Task1 hurdle (0.50xcap) | test | 23 | 93 | 47.8% | +24.66% | **+7.47%** | 14.81% | 0.68 | -10.69% |
| Task2 hurdle (|signal|>=0.00) | val | 14 | 138 | 50.0% | +12.77% | **+1.66%** | 10.28% | 0.24 | -12.89% |
| Task2 hurdle (|signal|>=0.00) | test | 27 | 204 | 25.9% | -18.25% | **-30.93%** | 16.76% | -2.04 | -32.43% |

## Side by side on TEST (strategy chosen on val)

| Mode | ML branch: strategy | ML net | CNN branch: strategy | CNN net | Buy & Hold net |
|---|---|---|---|---|---|
| Long only | Task1 hurdle (1.00xcap) | -8.43% | Task1 hurdle (0.50xcap) | +9.32% | +27.19% |
| Long + Short | Task1 hurdle (1.00xcap) | -6.83% | Task1 hurdle (0.50xcap) | +7.47% | +27.19% |
