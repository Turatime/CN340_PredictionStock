# Next-day forecast without world-market features (short design)

Date: 2026-11-16. Approved by the owner in conversation ("ได้ๆ").

## Intent and why
After the close on 16 Nov the owner wants the Task 1 forecast for 17 Nov, morning and afternoon, for ADVANC and
KBANK (4 prices), to show a professor, without waiting for the overnight world-market bars (the live predictor waits
until 09:16 for them).

## Goals
- One script, `predict_next_day.py` (repo root), run after the close: prints and saves 4 prices.
- Features known at the close of the last trading day only.

## Non-goals / anti-goals
- Do not touch `advanc/ml/task1_session/predict.py`, `results/live/config.json` or any `predictions.csv`
  (the live predictor is frozen, spec 2026-11-12 sec. 4).
- Not a submission. Output is a demo and is labelled as such.
- Do not claim the afternoon price is a real forecast: it is an estimate.

## Approaches
1. **New script reusing `task1_ml.core`** (chosen): select <= 5 features (|corr| <= 0.8), tune Ridge, pick lambda on inner CV,
   round to tick. Features = history only.
2. Add a `--no-world` flag to the frozen `predict.py` (rejected: breaks the freeze, risks the sent log).
3. Drop world features from the frozen config (rejected: the model must be re-tuned anyway).

## Design
- Candidates, morning: `core.candidates("morning")` minus `spx_ovn nk_ovn es_ovn thb_ovn hsi_ovn fut_late`.
  Afternoon: `h_` history features + `dow` + `h_` research features (no feature of the target day).
- Morning: base = last close (minus dividend if the target is an XD day), forecast = real.
- Afternoon: base = predicted morning price; move = history-only Ridge on the afternoon return; price = estimate.
- Window per set from `task1_ml/results/walkforward/v3/choice.json` (ADVANC 60 / all, KBANK 60 / 80).
- Target = next weekday after the last day in the data; `--target` overrides (holidays are not known).
- Refuses to run until the last day's closing bar (5m bar starting 16:35) is in the data; `--allow-partial` overrides.
- `--fetch` pulls ADVANC, KBANK (1h, 5m), SET50, SET:BANK, SET:ICT (1h) with `scripts/fetch_intraday.py`
  (modifies `data/`; restore with `git checkout -- data/`).
- Output: stdout table and `task1_ml/results/next_day/<target>.csv`.

## Left to the builder
Names of helper functions, table layout. Tests: feature lists contain no world feature, weekend skipping.
