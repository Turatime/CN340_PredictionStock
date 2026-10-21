# Task 4 with CNN predictions -- ADVANC (team split)

Same rules as the ML branch: costs = commission + VAT + half-tick spread; strategy chosen on val by net return, applied once to test. Chosen strategy marked with *.


## ADVANC -- Long only

| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |
|---|---|---|---|---|---|---|---|---|---|
| Buy & Hold | val | 1 | 201 | 100.0% | +10.66% | **+9.86%** | 0.72% | 0.64 | -13.11% |
| Buy & Hold | test | 1 | 204 | 100.0% | +28.03% | **+27.19%** | 0.66% | 1.53 | -10.53% |
| No trade | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| No trade | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task1 return-sized | val | 1 | 201 | 100.0% | +17.44% | **+9.31%** | 7.18% | 0.78 | -8.31% |
| Task1 return-sized | test | 2 | 195 | 100.0% | +29.06% | **+21.67%** | 5.90% | 1.89 | -5.66% |
| Task2 confidence-sized | val | 11 | 161 | 27.3% | +2.11% | **+0.53%** | 1.56% | 0.37 | -1.05% |
| Task2 confidence-sized | test | 17 | 101 | 41.2% | +0.68% | **-0.10%** | 0.77% | -0.11 | -0.83% |
| *Task1 hurdle (0.25xcap) | val | 4 | 191 | 75.0% | +16.16% | **+12.84%** | 2.90% | 0.79 | -13.11% |
| *Task1 hurdle (0.25xcap) | test | 10 | 163 | 50.0% | +26.35% | **+18.42%** | 6.45% | 1.21 | -13.63% |
| Task2 hurdle (|signal|>=0.00) | val | 11 | 161 | 27.3% | +9.29% | **+0.76%** | 8.10% | 0.15 | -13.27% |
| Task2 hurdle (|signal|>=0.00) | test | 17 | 101 | 52.9% | +4.75% | **-5.73%** | 10.54% | -0.41 | -14.91% |

## ADVANC -- Long + Short

| Strategy | Split | Round trips | Days in market | Win rate | Gross | **Net** | Costs | Sharpe (net) | Max DD (net) |
|---|---|---|---|---|---|---|---|---|---|
| Buy & Hold | val | 1 | 201 | 100.0% | +10.66% | **+9.86%** | 0.72% | 0.64 | -13.11% |
| Buy & Hold | test | 1 | 204 | 100.0% | +28.03% | **+27.19%** | 0.66% | 1.53 | -10.53% |
| No trade | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| No trade | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task1 return-sized | val | 1 | 201 | 100.0% | +17.44% | **+9.31%** | 7.18% | 0.78 | -8.31% |
| Task1 return-sized | test | 3 | 204 | 66.7% | +28.95% | **+21.06%** | 6.32% | 1.84 | -5.66% |
| Task2 confidence-sized | val | 23 | 201 | 26.1% | +2.10% | **+0.14%** | 1.94% | 0.10 | -1.15% |
| Task2 confidence-sized | test | 34 | 204 | 32.4% | +0.47% | **-0.80%** | 1.28% | -0.69 | -0.80% |
| *Task1 hurdle (0.25xcap) | val | 4 | 191 | 75.0% | +16.16% | **+12.84%** | 2.90% | 0.79 | -13.11% |
| *Task1 hurdle (0.25xcap) | test | 13 | 166 | 38.5% | +25.48% | **+15.19%** | 8.52% | 1.02 | -13.63% |
| Task2 hurdle (|signal|>=0.25) | val | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |
| Task2 hurdle (|signal|>=0.25) | test | 0 | 0 | - | +0.00% | **+0.00%** | 0.00% | 0.00 | 0.00% |

## Side by side on TEST (strategy chosen on val)

| Mode | ML branch: strategy | ML net | CNN branch: strategy | CNN net | Buy & Hold net |
|---|---|---|---|---|---|
| Long only | Task1 hurdle (1.00xcap) | -8.43% | Task1 hurdle (0.25xcap) | +18.42% | +27.19% |
| Long + Short | Task1 hurdle (1.00xcap) | -6.83% | Task1 hurdle (0.25xcap) | +15.19% | +27.19% |
