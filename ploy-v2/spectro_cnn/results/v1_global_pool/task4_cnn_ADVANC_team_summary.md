# Task 4 with CNN predictions -- ADVANC (team split)

Same rules as the ML branch: costs = commission + VAT + half-tick spread; strategy chosen on val by net return, applied once to test. Chosen strategy marked with *.


## ADVANC -- Long only

| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |
|---|---|---|---|---|---|---|---|---|---|
| Buy & Hold | val | 1 | 201 | 100.0% | +10.66% | **+9.86%** | 0.72% | 0.64 | -13.11% |
| Buy & Hold | test | 1 | 204 | 100.0% | +28.03% | **+27.19%** | 0.66% | 1.53 | -10.53% |
| No trade | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| No trade | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task1 return-sized | val | 3 | 180 | 100.0% | +13.69% | **+5.69%** | 7.29% | 0.53 | -9.53% |
| Task1 return-sized | test | 4 | 186 | 50.0% | +15.59% | **+8.58%** | 6.25% | 0.79 | -10.57% |
| Task2 confidence-sized | val | 2 | 166 | 100.0% | +0.76% | **+0.37%** | 0.38% | 0.42 | -0.76% |
| Task2 confidence-sized | test | 2 | 161 | 50.0% | +0.53% | **+0.25%** | 0.27% | 0.37 | -0.59% |
| Task1 hurdle (0.25xcap) | val | 3 | 170 | 66.7% | +12.96% | **+10.57%** | 2.13% | 0.71 | -13.11% |
| Task1 hurdle (0.25xcap) | test | 11 | 142 | 36.4% | +20.51% | **+12.29%** | 7.06% | 0.89 | -13.70% |
| *Task2 hurdle (|signal|>=0.00) | val | 2 | 166 | 100.0% | +12.59% | **+10.99%** | 1.43% | 0.74 | -13.11% |
| *Task2 hurdle (|signal|>=0.00) | test | 2 | 161 | 100.0% | +15.15% | **+13.63%** | 1.32% | 0.93 | -10.53% |

## ADVANC -- Long + Short

| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |
|---|---|---|---|---|---|---|---|---|---|
| Buy & Hold | val | 1 | 201 | 100.0% | +10.66% | **+9.86%** | 0.72% | 0.64 | -13.11% |
| Buy & Hold | test | 1 | 204 | 100.0% | +28.03% | **+27.19%** | 0.66% | 1.53 | -10.53% |
| No trade | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| No trade | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task1 return-sized | val | 6 | 201 | 66.7% | +13.52% | **+4.74%** | 8.05% | 0.46 | -9.53% |
| Task1 return-sized | test | 7 | 204 | 28.6% | +15.40% | **+7.81%** | 6.81% | 0.72 | -11.21% |
| Task2 confidence-sized | val | 5 | 201 | 60.0% | +0.76% | **+0.30%** | 0.45% | 0.34 | -0.76% |
| Task2 confidence-sized | test | 4 | 204 | 25.0% | +0.40% | **+0.09%** | 0.30% | 0.14 | -0.59% |
| Task1 hurdle (0.25xcap) | val | 5 | 172 | 40.0% | +10.58% | **+6.65%** | 3.60% | 0.49 | -13.11% |
| Task1 hurdle (0.25xcap) | test | 12 | 143 | 33.3% | +20.51% | **+11.61%** | 7.68% | 0.85 | -14.23% |
| *Task2 hurdle (|signal|>=0.00) | val | 5 | 201 | 80.0% | +13.90% | **+9.88%** | 3.57% | 0.64 | -13.11% |
| *Task2 hurdle (|signal|>=0.00) | test | 4 | 204 | 50.0% | +2.88% | **+0.16%** | 2.69% | 0.11 | -11.65% |

## Side by side on TEST (strategy chosen on val)

| Mode | ML branch: strategy | ML net | CNN branch: strategy | CNN net | Buy & Hold net |
|---|---|---|---|---|---|
| Long only | Task1 hurdle (1.00xcap) | -8.43% | Task2 hurdle (|signal|>=0.00) | +13.63% | +27.19% |
| Long + Short | Task1 hurdle (1.00xcap) | -6.83% | Task2 hurdle (|signal|>=0.00) | +0.16% | +27.19% |
