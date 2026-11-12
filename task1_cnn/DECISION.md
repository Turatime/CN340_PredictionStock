# Task 1: when the CNN replaces the forecast that is sent

Written 2026-11-13 ~04:10, while steps B–D (`task1_cnn/walkforward.py`) were running and before
any of their results were seen. Step A results were known (no window beat naive by more than 1 SE).

For each stock × round, the CNN forecast is sent instead of the current method only if **all three** hold:

1. **Beats naive on the 184 development days** (folds 1–5, step C): pooled `ratio < 1 − SE`
   (SE of the 5 fold ratios), the same rule `task1_ml` uses to choose a model.
2. **Beats ML on the same 184 days:** CNN pooled ratio < the pooled ratio of the best ML model of
   `task1_ml` v3 for that stock and round (`results/ml_best.csv`: the chosen model, or the best one
   tried when v3 chose naive).
3. **Not worse than naive on the 10 untouched days** (2026-10-29 .. 11-11, step D): `ratio ≤ 1.000`.

Otherwise the current method stays:

| stock | round | current method |
|---|---|---|
| ADVANC | morning, afternoon | ML, `advanc/ml/task1_session/predict.py` (config frozen 2026-10-29) |
| KBANK | morning, afternoon | naive |

Notes
- Rule 2 compares with `task1_ml` v3 because it has forecasts on exactly the same 184 days; the
  live ADVANC model (`predict.py`) was chosen on different validation days, so its ratio is not on
  the same footing.
- The result of this rule is written in `results/REPORT.md` (section "Decision"); nothing is changed
  after seeing B–D except applying this rule.
