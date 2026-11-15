# Next-day forecast Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `predict_next_day.py` prints and saves the 17 Nov morning and afternoon prices for ADVANC and KBANK from history-only features.

**Architecture:** One root script that reuses `task1_ml.core` (select, tune, lambda, fit, tick rounding) and `advanc.ml.task1_session` row builders. Pure helpers are unit-tested; the CLI is verified by one manual run on current data.

**Tech Stack:** Python 3, pandas, numpy, pytest (venv `~/.venvs/cn340-cnn`), existing `scripts/fetch_intraday.py`.

**Spec:** `docs/superpowers/specs/2026-11-16-next-day-forecast-design.md`

## Global Constraints

- Do not edit `advanc/ml/task1_session/predict.py`, `results/live/config.json`, or any `predictions.csv`; never write to them.
- Do not commit or push (the owner has not asked).
- Max 5 features, `corr_max` 0.8, grid `core.GRIDS["strong"]`, windows from `task1_ml/results/walkforward/v3/choice.json` ("60", "all", "80").
- Output file `task1_ml/results/next_day/<target>.csv`; afternoon rows are labelled `estimate`.
- Morning drops `spx_ovn nk_ovn es_ovn thb_ovn hsi_ovn fut_late`; afternoon uses only `h_` history features and `dow`.

## Review Focus

1. KBANK data stops at 11 Nov: the script must refuse with a message naming the file, not use a stale base.
2. Run before the 16:35 closing-auction bar is in the data: refuse unless `--allow-partial`.
3. A live feature is NaN (for example `d_imb`): that set falls back to naive with a note, no crash.
4. Feature selection returns no features: price = base, move 0, no error.
5. Target would fall on a Saturday or Sunday: skip to Monday.

---

### Task 1: Pure helpers

**Files:**
- Create: `predict_next_day.py`
- Test: `tests/task1_ml/test_next_day.py`

**Interfaces:**
- Produces: `DROP_MORNING: tuple[str, ...]`; `history_only_candidates(round_name: str) -> list[str]`; `next_trading_day(last_day: pd.Timestamp) -> pd.Timestamp`; `closing_bar_present(bars_5m: pd.DataFrame, day: pd.Timestamp) -> bool` (`bars_5m` indexed by bar start time, tz-aware Bangkok).

- [ ] **Step 1: Write failing tests** in `tests/task1_ml/test_next_day.py`: `test_morning_candidates_have_no_world_feature` (none of `DROP_MORNING` in the list, `"vola_20"` in it); `test_afternoon_candidates_are_history_only` (every name starts with `h_` or equals `dow`; `"morn_ret_today"` not in it); `test_next_trading_day_skips_weekend` (`2026-11-13` -> `2026-11-16`, `2026-11-16` -> `2026-11-17`); `test_closing_bar_present` (frame whose last bar starts 16:30 -> False, with a 16:35 bar -> True).
- [ ] **Step 2: Run** `~/.venvs/cn340-cnn/bin/python -m pytest tests/task1_ml/test_next_day.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the three helpers and `DROP_MORNING` in `predict_next_day.py`. Afternoon list = `["h_" + f for f in HIST] + ["dow"] + ["h_" + f for f in RESEARCH_HIST]` (from `advanc.ml.task1_session.features.build` and `task1_ml.features`); morning list = `core.candidates("morning")` minus `DROP_MORNING`.
- [ ] **Step 4: Run** the same command. Expected: 4 passed.

### Task 2: Rows and one forecast

**Files:**
- Modify: `predict_next_day.py`
- Test: `tests/task1_ml/test_next_day.py`

**Interfaces:**
- Consumes: Task 1 helpers.
- Produces: `build_rows(ticker: str, round_name: str, target: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]` returning (training rows with the candidate columns plus `date, close, y_price, y_ret_bps`, live row as one Series with the same columns, `y_price` NaN); `forecast_set(train: pd.DataFrame, live: pd.Series, cands: list[str], window: int | None, base: float) -> dict` with keys `price, base, steps, move, lam, feats, note` (`price` on the SET tick grid).

- [ ] **Step 1: Write failing tests** with a seeded synthetic frame (200 days, one feature `x` with `y_ret_bps = 40 * x + noise`, `close` 300): `test_forecast_set_price_on_tick_grid` (`price % 1.0 == 0`, `len(feats) <= 5`); `test_forecast_set_no_feature_is_naive` (all features constant -> `price == base`, `steps == 0`); `test_forecast_set_nan_live_feature_falls_back` (live `x` NaN -> `price == base`, `note` non-empty).
- [ ] **Step 2: Run** the three tests. Expected: FAIL.
- [ ] **Step 3: Implement `forecast_set`**: `core.recent(train, target)` -> `core.select_features(..., max_feats=5, corr_max=0.8)` -> `core.tune(..., grid=core.GRIDS["strong"])` for Ridge -> `core.inner_moves` + `core.pick_lambda` -> `core.fit_moves(["Ridge"], params, Xtr, tr, Xlive, [base])` on `core._train_days` rows; price = `round_to_tick(base + lam * move)`; NaN live feature or empty selection returns the naive dict with a note.
- [ ] **Step 4: Implement `build_rows`**: morning = `morning_rows(load_sources("5m", ticker), next_date=target)` then `add_research(rows, ticker, "morning", "5m")`, replace inf with NaN, last row is live; afternoon = training from `core._rows(ticker, "afternoon")`, live row from the last row of `history_features(adj)` and `history_research(adj, raw, sec)` renamed with the `h_` prefix plus `dow = target.dayofweek` (`adj, raw` from `task1_ml.features._stock_days`, `sec` as in `add_research`).
- [ ] **Step 5: Run** `~/.venvs/cn340-cnn/bin/python -m pytest tests/task1_ml/test_next_day.py -q`. Expected: 7 passed.

### Task 3: CLI, freshness checks, fetch, output

**Files:**
- Modify: `predict_next_day.py`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces: `main(argv: list[str] | None = None) -> int` with flags `--target YYYY-MM-DD`, `--fetch`, `--allow-partial`; `check_fresh(ticker: str, target: pd.Timestamp, allow_partial: bool) -> None` raising `SystemExit` with a message naming `data/<ticker>_1h.csv` or `_5m.csv`.

- [ ] **Step 1: Implement `check_fresh`**: last 1h day of the ticker must be the last weekday before `target`; unless `allow_partial`, `closing_bar_present` on its 5m bars (Review Focus 1, 2).
- [ ] **Step 2: Implement `--fetch`**: run `scripts/fetch_intraday.py --drop-forming 15` for `ADVANC KBANK` (`--intervals 1h 5m`) and `SET:SET50 SET:BANK SET:ICT` (`--intervals 1h`) via `subprocess`, stop on a non-zero exit.
- [ ] **Step 3: Implement `main`**: target = `--target` or `next_trading_day(last ADVANC 1h day)`; for each ticker run morning first, then afternoon with `base` = the morning price; print a 4-row table (ticker, round, base, move, price, steps, features, label `forecast` or `estimate`); write `task1_ml/results/next_day/<target>.csv`; print a line saying nothing was written to any `predictions.csv`.
- [ ] **Step 4: Manual verification** (data to 13 Nov, so predict Mon 16 Nov): `~/.venvs/cn340-cnn/bin/python predict_next_day.py --fetch --target 2026-11-16 --allow-partial`. Expected: 4 rows, each price within 3 ticks of its base, CSV written, `git status` shows only the new files plus `data/`.
- [ ] **Step 5: Restore data and run the suite**: `git checkout -- data/`; `~/.venvs/cn340-cnn/bin/python -m pytest tests/task1_ml -q`. Expected: all pass.
