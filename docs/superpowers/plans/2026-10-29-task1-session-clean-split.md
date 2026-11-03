# Task 1 Session: Clean Split, Re-selection and Live Predictor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-select every Task 1 choice inside train only, compare a few finalists on one clean val, freeze the config, and add a daily predictor that sends whole-step prices.

**Architecture:** One split module defines train/val/test by date. `select.py` makes every ML choice with walk-forward CV inside train and writes candidate configs; `finalists.py` scores ML and CNN finalists walk-forward on val (hyperparameters re-tuned on each refit's own past) and writes the frozen `results/live/config.json`; `predict.py` reads only that file. CNN gets its own clean script with early stopping on the last 20% of train days.

**Tech Stack:** Python 3.9 venv `~/.venvs/cn340-cnn`, pandas 2.3.3, scikit-learn 1.6.1, torch 2.2.2, pytest (new, dev only).

**Spec:** `docs/superpowers/specs/2026-10-29-task1-session-clean-split-design.md`

## Global Constraints

- train = target days up to 2026-04-29; val = 2026-04-30 to 2026-10-28; test = 2026-10-29 onward. Nothing is chosen on test; val only picks one finalist per round (at most about five finalists).
- Answers are whole price steps from the base (SET tick table in `evaluation/extra.py`); tie toward the base.
- Every feature and image must be causal (L1 rebuild at 09:00 / 12:30 must match).
- No Supabase, scheduling or web changes.

## Review Focus

- A source with no bars before a cut (ES1/USDTHB before 2025): rows get NaN, nothing crashes (test in Task 1).
- A selection or tuning step that reads a val day (date > 2026-04-29): must be impossible (test in Task 2).
- A live run on a day whose afternoon bars do not exist yet: the predictor must use the partial day and the morning close as base (test in Task 5).
- An XD target day in the morning round: base = previous close minus dividend (test in Task 5).
- The frozen config naming a feature the predictor cannot build: fail loudly before printing a price (test in Task 5).

---

### Task 1: Split module, `price_at` fix, stale config removed

**Files:**
- Create: `advanc/ml/task1_session/split.py`, `tests/task1_session/test_split.py`, `requirements-dev.txt` (`pytest==8.3.3`)
- Modify: `advanc/ml/task1_session/features/build.py` (`price_at`), `advanc/ml/task1_session/config.py` (drop `SEND_NAIVE`, `ROUND_TO_TICK`, `PICK_OVERRIDE`, `LIVE_METHOD`; add `TRAIN_END = "2026-04-29"`, `VAL_END = "2026-10-28"`), `advanc/ml/task1_session/run.py` (stop reading removed names)

**Interfaces:**
- Produces: `split.part(dates) -> np.ndarray[str]` with values "train"/"val"/"test"; `split.train_mask(df)`, `split.val_days(round_name) -> list[pd.Timestamp]` (val target days present in the 1h base dataset).

- [ ] Step 1: tests `test_price_at_empty_returns_nan` (empty bars, 3 cuts → 3 NaN) and `test_part_boundaries` (2026-04-29 → "train", 2026-04-30 → "val", 2026-10-28 → "val", 2026-10-29 → "test").
- [ ] Step 2: run `~/.venvs/cn340-cnn/bin/python -m pytest tests/task1_session -q`, expect 2 failures.
- [ ] Step 3: implement; `price_at` returns `np.full(len(cuts), np.nan)` when `bars` is empty.
- [ ] Step 4: tests pass; `python -c "import advanc.ml.task1_session.run"` imports.
- [ ] Step 5: commit.

### Task 2: Clean ML selection inside train (`select.py`)

**Files:**
- Create: `advanc/ml/task1_session/select.py`, `tests/task1_session/test_select.py`
- Modify: `advanc/ml/task1_session/ticks.py` (export `nearest_steps`, `steps`, a `answer(prob, value, base, tick, tau)` helper with move threshold `tau`)

**Interfaces:**
- Consumes: `split.train_mask`, `ticks.steps`, `ticks.nearest_steps`, `data.dataset.build_dataset`, `load_sources`, `features.build.feature_list`, `task1_price.data.splits.day_folds`.
- Produces: `results/select/<round>.json`: list of candidates `{classifier, interval, groups, features, params, tau, calibrate, cv_rmse_ratio}`, one per classifier (Logit, RandomForest, HistGB), each the best over intervals {5m, 15m, 30m, 1h} × group sets {base+detail, base+detail+market+world, all+extra}. `select.score_cv(frame, feats, clf_factory, folds, tau, calibrate) -> float` (mean over folds of RMSE(answer)/RMSE(naive)).

Decisions: feature selection forward then backward with a multinomial Logit (C=0.1) scorer on the step target, 3 expanding folds inside train; then per classifier a grid (Logit C {0.01, 0.05, 0.2, 1}; RF depth {2,3,5} × leaf {20,50}; HistGB depth {2,3} × lr {0.02,0.05} × leaf {30,60}), `tau` in {0.5, 0.6, 0.75}, `calibrate` in {none, sigmoid (CalibratedClassifierCV, TimeSeriesSplit(3))}; pick by `cv_rmse_ratio`, ties to the simpler setting. Classes clipped to -3..+3 as now.

- [ ] Step 1: test `test_selection_never_reads_val`: monkeypatch the frame passed to `score_cv` and assert `max(date) <= 2026-04-29` for every call; test `test_answer_threshold` (`expected=0.6, tau=0.75 → 0 steps`; `expected=-0.8, tau=0.75 → -1`; `expected=0.5, tau=0.5 → 0`).
- [ ] Step 2: run, expect failures.
- [ ] Step 3: implement `select.py` with `main(--rounds, --jobs)`; run it on both rounds in parallel processes.
- [ ] Step 4: tests pass; `results/select/morning.json` and `afternoon.json` exist with 3 candidates each.
- [ ] Step 5: commit code and `results/select/`.

### Task 3: Clean CNN selection (`advanc/cnn/task1_session/clean.py`)

**Files:**
- Create: `advanc/cnn/task1_session/clean.py`
- Modify: `advanc/cnn/task1_session/intervals.py` (make `build_samples` take `n_bars`)

**Interfaces:**
- Consumes: `intervals.build_samples`, `close_morning_at_1230`, `official_base`, `run.train_predict`, `split`.
- Produces: `results/clean/<round>.json` `{interval, n_bars, lr, epochs, inner_rmse_ratio}` chosen on the last 20% of train days (early stopping on the same inner days, never val); `clean.fit_predict(round, cfg, train_until, predict_days) -> np.ndarray` (price per day, whole steps).

Decisions: intervals {5m, 15m, 30m, 1h}, `n_bars` {30, 60}, `lr` {1e-3, 3e-4}, 3 seeds; `train_predict` gains an `lr` argument.

- [ ] Step 1: add `assert` inside `clean.py` that inner and early-stop days are ≤ 2026-04-29; run `--fast` (1 seed, 5 epochs) to check it runs.
- [ ] Step 2: full run in background; config files written.
- [ ] Step 3: commit.

### Task 4: Finalists on val and the frozen config (`finalists.py`)

**Files:**
- Create: `advanc/ml/task1_session/finalists.py`

**Interfaces:**
- Consumes: Task 2 candidates, Task 3 CNN config, `ticks.walk_forward_probs` logic generalised to per-refit re-tuning (grid of Task 2 for that classifier, inner folds on the refit's own past only).
- Produces: `results/live/config.json` `{round: {method, classifier|cnn, interval, groups, features, grid, tau, calibrate, chosen_on: "val 2026-04-30..2026-10-28", val_ratio, val_dm_p}}`, `results/live/VAL.md` (all finalists' val ratio, DM p, bootstrap 90% interval, luck test as in the review), `results/live/val_predictions.csv`.

Decisions: finalists per round = the 3 classifiers of Task 2 + their equal-weight probability average + the CNN of Task 3 (CNN refit every 20 days on val, ML every 5). Pick lowest val RMSE; if no finalist is below naive on val, the round sends naive (method "naive").

- [ ] Step 1: run; check that each refit's tuning frame ends before its block (assert in code).
- [ ] Step 2: commit `finalists.py` and `results/live/`.

### Task 5: Live predictor and daily fetch (`predict.py`)

**Files:**
- Create: `advanc/ml/task1_session/predict.py`, `tests/task1_session/test_predict.py`
- Modify: `scripts/fetch_intraday.py` (no change expected; `predict.py` calls it via subprocess with the tickers the config needs)

**Interfaces:**
- Consumes: `results/live/config.json`, `data.dataset` row builders, Task 2/4 fitting code.
- Produces: CLI `python -m advanc.ml.task1_session.predict --round morning|afternoon [--asof ISO] [--no-fetch]` printing `ADVANC <round> <target date>: <price> (base <base>, move <k> steps)` and appending to `results/live/predictions.csv` (`made_at, round, target_date, base, steps, price, method`). `--asof` cuts all sources at that time (used by tests and dry runs).

- [ ] Step 1: tests: `test_afternoon_partial_day` (asof 2026-10-28 12:46 → target 2026-10-28, base = morning close 338); `test_morning_xd_base` (asof the morning of 2026-02-27 → base = close of 2026-02-26 minus 27.41); `test_unknown_feature_fails` (config with a bad feature name → SystemExit before printing); `test_matches_walk_forward` (asof 2026-10-28 12:46 price equals the val walk-forward prediction for 2026-10-28 when refit on the same past).
- [ ] Step 2: run, expect failures; implement; tests pass.
- [ ] Step 3: commit.

### Task 6: Labels, docs, cleanup

**Files:**
- Modify: `advanc/ml/task1_session/intervals.py` (add `uses_interval_features` column; label an interval whose chosen features use none of its own bars as e.g. `1m (no 1m feature)`), `advanc/ml/task1_session/README.md` (new top section "Clean split (2026-10-29)" with the split, finalists, frozen config and the review's leakage finding; mark older studies as before the clean split; remove contradicting statements), `advanc/cnn/task1_session/README.md`, `advanc/ml/task1_session/results/afternoon|morning/chosen_model.json` (add `"superseded_by": "results/live/config.json"`).

- [ ] Step 1: rerun `intervals.py` (ML) to refresh the labels; check the CSV has the new column.
- [ ] Step 2: rewrite READMEs; commit; push to `final`.
