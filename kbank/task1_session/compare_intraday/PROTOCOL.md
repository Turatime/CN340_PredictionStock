# KBANK Task 1: fair comparison of classic ML, ANN, CNN and naive

**Status: Approved development protocol with recorded amendments.** The
original comparison and v1 runs are complete. The v2 development work below
requires explicit user approval before tuning; it does not authorize sealed
test evaluation.

## 1. Phase 0: current state

### Existing experiment

The reviewed v1/v2 experiment is a **daily session-endpoint** task, not a
next-5-minute-bar task:

- Morning predicts the next trading day's morning endpoint from the previous
  day's feed close. Afternoon predicts one of two separate feed-based afternoon
  endpoints from the morning close. The afternoon alternatives are not treated
  as interchangeable or as verified official closes.
- Inputs are fixed P/M blocks from the previous close and, for afternoon, the
  current morning. The shared input contract contains observed-only OHLCV block
  summaries, masks, and calendar features; the CNN additionally receives the
  corresponding masked sequence.
- Its split boundaries are train before 2026-10-12, validation
  `[2026-10-12, 2026-10-21)`, and sealed test from 2026-10-21 onward. The
  development builder filters dates at the test cutoff before numeric OHLCV
  conversion and has no test loader.
- The previous 5m full-history cohort had 71 eligible training days and 5
  validation days for morning; afternoon had 70 and 5. Its expanding folds
  were 32 fit days / 10 validation days and 50 / 10. These are one target row
  per eligible day, so the fold sizes were respectively 32/10 and 50/10 rows,
  not intraday bar counts.
- Its neural gate retains naive unless the candidate beats naive on ensemble
  validation RMSE, all three seeds beat naive, and both chronological
  validation halves improve. All three are still required; v2 did not promote a
  neural model.

The current branch also contains the later Premium 5m data snapshot. Its
development-only portion in `data/KBANK_5m.csv`, read only up to the existing
cutoff, has **19,944 bars across 317 observed dates**, from 2025-06-30 through
2026-10-20. The old v1/v2 findings describe the earlier 5,165-bar / 82-date
snapshot; they must not be presented as results on this expanded dataset. The
v2 provenance records source-code hashes and explicitly says test was not
opened, but does not record a hash for this later data snapshot. A new run must
record a development-only data hash and the frozen input/config hashes.

The current strict contiguous-window candidate counts are below. Each sample
uses only real, consecutive 5m bars within one continuous session; no missing
bar or label is synthesized. Counts are examples, not independent observations.

| Window W | Horizon h | Pre-cutoff samples |
|---:|---:|---:|
| 6 | 1 | 15,686 |
| 6 | 3 | 14,386 |
| 6 | 6 | 12,458 |
| 12 | 1 | 11,821 |
| 12 | 3 | 10,549 |
| 12 | 6 | 8,653 |
| 24 | 1 | 4,289 |
| 24 | 3 | 3,057 |
| 24 | 6 | 1,219 |

These are raw eligible windows over all dates before cutoff, before allocating
outer folds. The data still has source/calendar/arrival-time limitations in
`common/DATA_CONTRACT.md`. The ignored 8-row
`data/KBANK_1m_archive.csv` is only a format example and adds no observations.
1m remains a pipeline smoke check only.

### Reuse and new work

Reuse where appropriate: the cutoff and test firewall, chronological dates,
strict timestamp/session checks, no-imputation rule, train-only preprocessing,
fixed random seeds, naive baseline, artifacts/provenance discipline, and the
existing CPU PyTorch environment. Review the old builder and reports as
historical context, not as the new target builder.

Build only in this new comparison area: next-bar target/window construction,
bar-level features shared across model families, nested walk-forward folds and
purging, classical-model adapters, comparable tuning, bar-level metrics,
day-block uncertainty estimates, automated leakage tests, and a new run
manifest. Do not edit the existing reviewed runtime or reuse its daily
endpoint labels as next-bar labels.

## 2. Scope and data firewall

- Primary source: `data/KBANK_5m.csv`; timezone `Asia/Bangkok`; preserve source
  timestamps and rows. No 1m/5m stacking or cross-frequency input.
- The cutoff is immutable: `target timestamp < 2026-10-21` is development data;
  timestamps at or after 2026-10-21 are sealed test data.
- The development reader must stop at the cutoff before numeric conversion.
  No test metrics, labels, model selection, normalization, CV, early stopping,
  or plots using test values before freeze.
- Do not infer missing bars, fill OHLCV, fabricate targets, silently pick a
  conflicting value, or cross a lunch/overnight/session boundary.
- A candidate is admitted only if its complete input window and all bars
  through the target horizon are present at exact 5-minute spacing in the same
  continuous session. Missing/non-grid timestamps invalidate the affected
  windows. Record exclusions and coverage; do not impute.
- The feed's split-adjustment and bar timestamp semantics remain provenance
  limitations. Record the data source, file format, development-only SHA-256,
  row/date counts, code/config hashes, package versions, and all exclusions in
  each new run.

## 3. Prediction unit, target, and common input

One sample is a forecast origin at bar `t`. The input is the previous `W`
observed 5m bars **including bar t**; the target is the observed close at bar
`t+h`, where all intervening bars exist and remain in the same continuous
session. Do not create a sample whose input or target crosses a session gap.

Every fitted model learns the same relative target:

`y = log(close[t+h] / close[t])`

Convert every model output back to price before scoring:

`predicted_close[t+h] = close[t] * exp(predicted_y)`

All comparisons for a given `(W, h, feature set, fold)` use exactly the same
sample origins, labels, windows, and target prices. CNN receives the common
`[W, channels]` sequence. Classical models and MLP receive a deterministic
flattening of that same sequence; flattening may change representation, not
the information or sample.

**Primary track:** `W=12` (60 minutes), `h=1` (one 5m bar), price-only OHLC
channels. Use each bar's OHLC relative to `close[t]` as
`value / close[t] - 1`; the per-window transform uses no fitted statistics.

**Predeclared one-factor-at-a-time ablations** (not a full Cartesian search):

1. Window: `W=6` and `W=24`, holding `h=1` and price-only OHLC fixed.
2. Features: at `W=12, h=1`, compare price-only OHLC with OHLCV plus fixed,
   causal within-window features. The augmented channels are `log1p(volume)`,
   `(high-low)/close[t]`, cumulative log return from the first close in the
   window, and trailing-three-bar realized volatility (using only available
   within-window returns; zero when fewer than two closes are available).
3. Horizon: `h=3` and `h=6`, holding `W=12` and price-only OHLC fixed.

Fit all learned feature/scaler statistics on the current fit partition only.
For OHLCV features, transform volume with `log1p` before fitting its scaler.
Fit one mean/std per channel over the training windows and all their time
positions; apply this same channel scaler before giving the sequence to CNN or
flattening it for the other models. Fit a separate target mean/std on training
log returns only. Persist all fit timestamps and scaler values. Use the same
feature definitions and train rows for every model in a track.

## 4. Folds, embargo, and counts

Use five chronological **outer** folds. Each validation fold is the next 20
observed dates, working backwards from the last pre-cutoff date. Before each
validation block, exclude the immediately preceding complete observed trading
date from fitting as an embargo. A full date is longer than the maximum
`W+h = 24+6 = 30` five-minute slots; apply this same, conservative date-level
gap to every model, window, and horizon. Within a date, windows remain strictly
session-bounded. Do not use any date at or after cutoff.

The proposed outer date blocks and exact primary-track sample counts from the
current pre-cutoff snapshot are:

| Fold | Fit dates (after embargo) | Embargo date | Validation dates | Fit samples W12/h1 | Validation samples W12/h1 |
|---:|---|---|---|---:|---:|
| 1 | 2025-06-30–2026-05-21 (216 dates) | 2026-05-22 | 2026-05-25–2026-06-23 (20) | 8,026 | 760 |
| 2 | 2025-06-30–2026-06-22 (236 dates) | 2026-06-23 | 2026-06-24–2026-07-21 (20) | 8,786 | 759 |
| 3 | 2025-06-30–2026-07-20 (256 dates) | 2026-07-21 | 2026-07-22–2026-08-21 (20) | 9,545 | 760 |
| 4 | 2025-06-30–2026-08-20 (276 dates) | 2026-08-21 | 2026-08-24–2026-09-18 (20) | 10,305 | 744 |
| 5 | 2025-06-30–2026-09-17 (296 dates) | 2026-09-18 | 2026-09-21–2026-10-20 (20) | 11,053 | 734 |

For the primary `W=12` track, validation counts per fold are `760, 759, 760,
744, 734` for h=1; `680, 679, 680, 664, 652` for h=3; and `560, 559, 560,
544, 533` for h=6. The totals and fold counts exclude 16:30/16:35 feed bars,
which were included in an earlier rough count but are outside the continuous
session windows. Different windows/horizons use the same date folds but
different valid sample counts. Recompute and assert all counts from the frozen
development snapshot before fitting; stop if they do not match or if source
rows/configuration differ.

Hyperparameter selection must be nested inside each outer fit partition:
three expanding inner folds, each with a 20-date validation block and the same
one-date embargo, ending at that outer fit partition's latest dates. Inner-fold
validation selects hyperparameters/early-stopping epochs; the outer validation
block is used only for the out-of-fold comparison. For ANN/CNN, stop on the
inner validation fold; select epochs there, then refit on the complete outer
fit partition using that epoch count. Outer labels must never set epochs.

## 5. Models and equal tuning budget

Baselines (fixed, no tuning):

- Naive: `predicted_close = close[t]`.
- Drift: fit the mean same-session 5m log return on the current fit partition,
  then forecast `close[t] * exp(h * mean_return)`.
- Simple moving average: mean of the last three observed closes in the input
  window; no cross-session values.

Fitted regressors:

- Classic ML: Ridge, Lasso, Random Forest, XGBoost, and RBF-SVR.
- ANN: small MLP on the flattened common input.
- CNN: small 1D-CNN on the sequence-shaped common input.

Each fitted regressor receives exactly six configurations per track, evaluated
on the same three inner folds. Neural configurations use five fixed seeds
`0..4` per fold/configuration; stochastic classic models use the same five
seeds, and deterministic models report identical repeated runs as such (do not
present duplicates as independent evidence). Report seed-level and five-seed
mean predictions. Baselines receive no search budget.

Proposed six-point grids, to be frozen exactly before implementation:

| Model | Six configurations |
|---|---|
| Ridge | `alpha ∈ {1e-4, 1e-3, 1e-2, 0.1, 1, 10}` |
| Lasso | same six alpha values |
| Random Forest | `n_estimators=200`; `(max_depth, min_samples_leaf)` = `(3,5)`, `(3,20)`, `(5,5)`, `(5,20)`, `(8,5)`, `(8,20)` |
| XGBoost | `(depth, learning_rate, estimators)` = `(2,.03,100)`, `(2,.03,300)`, `(2,.1,100)`, `(3,.03,100)`, `(3,.1,100)`, `(3,.1,300)` |
| RBF-SVR | six combinations `C ∈ {0.1,1,10}` × `epsilon ∈ {0.001,0.01}`; `gamma=scale` |
| MLP | `(hidden width, dropout, weight decay)` = `(16,0,1e-4)`, `(16,.1,1e-3)`, `(32,0,1e-3)`, `(32,.1,1e-4)`, `(64,0,1e-4)`, `(64,.1,1e-3)`; one hidden layer, ReLU, parameter cap 5,000 |
| 1D-CNN | `(channels, kernel, dropout, weight decay)` = `(8,3,0,1e-4)`, `(8,5,.1,1e-3)`, `(8,3,.1,1e-3)`, `(16,3,0,1e-3)`, `(16,5,.1,1e-4)`, `(16,5,0,1e-3)`; two Conv1D/ReLU blocks, parameter cap 5,000 |

Use the same primary inner-selection objective (price RMSE) and same fixed
search budget for every fitted model. For MLP/CNN, use Adam with learning rate
`1e-3`, batch size `256`, normalized-log-return MSE, at most 100 epochs and
patience 10 on the inner validation fold; these are fixed across all neural
trials. The six XGBoost tuples, preprocessing, optimizer, batch size, epoch
limit, and software versions are locked in the run config before any fit. Use
no test-informed search-space changes. Add required ML libraries only in a new
isolated requirements file after protocol approval; the existing training
environment currently lacks scikit-learn and XGBoost.

## 6. Metrics, aggregation, and decision rule

Score on predicted **price**, never scaled target:

- Primary selection and decision metric: RMSE.
- MAE, MAPE, and MASE remain required companion metrics; a lower RMSE does
  not imply a lower MAE or uniformly smaller errors.
- In the current primary validation folds, approximately 60% of target closes
  equal `close[t]`. Naive therefore has exactly zero error on those rows, which
  strongly benefits its MAE. RMSE gives greater weight to larger errors on the
  remaining changed-price rows. This explains why models can have lower RMSE
  but higher MAE/MASE than naive; report the trade-off without changing the
  predeclared RMSE superiority gate or claiming universal improvement.
- Report MAE, RMSE, MAPE, MASE, and their ratios to the naive values for every
  model and outer fold. MAPE is defined only for positive target prices.
- MASE denominator is the fit-fold mean absolute one-step naive price change
  between adjacent real 5m bars in the same session; fit-fold values only.
- Secondary directional accuracy: sign of predicted versus actual
  `close[t+h] - close[t]`; report against 50% and a majority-direction
  baseline fitted from the corresponding fit partition. Ties are defined
  consistently as non-up. Also report directional accuracy restricted to
  validation rows where actual close changed; an unchanged actual price is
  excluded from this conditional metric.
- Report the fraction of predictions whose absolute move from `close[t]` is
  strictly less than one SET price tick. Apply the tick size for the observed
  `close[t]` price tier.
- Report all outer-fold values, five-seed mean ± standard deviation where
  applicable, and pooled outer out-of-fold predictions. Keep days as the
  uncertainty unit; overlapping bar windows are not independent samples.

For inferential comparisons, use paired moving-block bootstrap over complete
trading dates (block length five dates, 10,000 resamples) on pooled outer-fold
out-of-fold predictions. Report 95% confidence intervals for RMSE and MAE
differences versus naive and between the selected ML/ANN/CNN group predictions.
Apply Holm correction to the predeclared primary-track superiority tests.
The primary track is confirmatory within development only; ablations are
exploratory. A model/group is called better than naive only if it has lower
pooled outer OOF RMSE, wins at least four of five outer folds, and its
Holm-adjusted paired 95% CI for RMSE difference versus naive is wholly below
zero. Otherwise report that superiority was not established and retain naive
as the default. Do not infer significance from the number of overlapping
five-minute windows.

Within each outer fold, choose each group's candidate using inner folds only.
Use outer-fold predictions to compare groups; do not select a winning
hyperparameter from outer scores. Freeze final per-group configurations from
development-only nested CV before any test access.

## 9. Recorded amendment

- **2026-11-01 18:21:59 +07:00** — Clarified the interpretation of the
  already predeclared RMSE decision gate because baseline/classical results show
  a conflict between RMSE and MAE/MASE. Around 60% of validation closes are
  unchanged, giving naive exact zero errors on those observations and a
  structural advantage in MAE. RMSE remains the primary gate as approved;
  companion metrics and unchanged-price/changed-price diagnostics must make
  this trade-off explicit. Directional accuracy on changed-price rows and
  predictions smaller than one price tick are supplementary diagnostics only.
  This amendment does not change model grids, folds, seeds, or selection
  criteria.
- **2026-11-01 22:24:21 +07:00** — Clarified the planned Holm families for the
  final primary-track analysis: omit the degenerate MA3-versus-MA3
  self-comparison, while retaining every non-self model-versus-naive and
  model-versus-MA3 contrast. The Classic representative for each outer fold is
  selected solely by the lowest mean inner-validation RMSE across its fixed
  model/configuration candidates; outer predictions are used only for scoring
  and paired group comparison. This records the analysis implementation and
  does not alter model tuning, folds, metrics, or superiority criteria.
- **2026-11-02 03:17:35 +07:00** — For the exploratory `W=24, h=1, OHLC`
  ablation only, ANN/CNN are omitted after the frozen ANN width-64 architecture
  exceeded the 5,000-parameter cap (6,273 parameters). The user approved
  classical-only reporting for this track. No neural config or parameter cap
  was changed; all other ablation tracks retain their approved model groups and
  tuning budgets.
- **2026-11-02 18:44:07 +07:00** — For the one-time sealed evaluation of the
  primary `W=12, h=1, OHLC` track only, the paired non-circular day-block
  bootstrap uses two-date blocks instead of the five-date development-analysis
  blocks. The sealed test has only five target dates, so five-date blocks would
  make every resample the same five-date set and yield a degenerate interval.
  Two-date blocks are sampled from the four available contiguous starts, with
  blocks concatenated and truncated to five dates. This test-only amendment
  does not alter development folds, model selection, training configurations,
  or the sealed-test firewall. The resulting intervals remain highly
  uncertain because they are based on only five dates. Models are frozen from
  the last completed outer fold's inner-validation selections, then refit on
  all pre-cutoff development samples. The freeze manifest and runner must be
  committed/tagged before opening test labels; test evaluation requires a
  separate explicit user approval and may run only once. A timestamp-only
  inventory found 315 raw rows on five target dates, of which 310 fall in the
  continuous-session slots and 190 form eligible W12/h1 windows; no test OHLCV
  values or labels were read for this inventory.
- **2026-11-05 10:35:27 +07:00** — Hardened the sealed-test runner after a
  freeze-gate process exited with Windows status `0xC000070A`
  (`-1073740022`). The failure was not reproducible in a later fresh process,
  so its original cause is unknown. To reduce native-runtime exposure, the
  freeze gate now avoids eager NumPy/PyTorch/scikit-learn/XGBoost imports and
  does not hash/read the full source file; it validates only committed
  development artifacts and the frozen metadata. The test-training imports
  occur only after explicit execution authorization. The runner now persists a
  per-attempt run state and provenance events, checkpoints each model's
  predictions as soon as that model completes, permits a recorded retry only
  when a prior attempt failed or was interrupted before any prediction file
  exists, and refuses retries after any partial prediction or completed run.
  These changes do not authorize test access.
- **2026-11-05 18:22:21 +07:00** — Adjusted only the development dry-run
  verification tolerance after observing a deterministic Ridge MAE difference
  of approximately `1.0e-8` (relative difference approximately `2.3e-8`)
  against the stored development result. The dry-run had supplied Ridge
  features as `float32`, while the original classic runner flattened features
  as `float64`; the harness now matches the original Ridge dtype. For
  deterministic baseline/Ridge metric comparisons, accept relative differences
  up to `1e-6`; for ANN/CNN retain the already-reported per-seed standard
  deviation bound. This is a tooling comparison tolerance only, not a model
  selection, validation, or acceptance threshold, and it was changed after
  observing the Ridge discrepancy. No frozen model configuration or epoch
  count changed.
- **2026-11-05 18:28:26 +07:00** — Approved the v2 development-only plan and
  Track C gate before any v2 tuning. The current source file ends at
  2026-10-28; a timestamp-only count found no dates absent from freeze v1.
  Any additional test dates require a refreshed data file whose SHA-256 is
  recorded before opening its OHLCV/labels, and only dates not present in the
  freeze-v1 test inventory may count as new test observations. The underlying
  reference implementation/code commit at amendment time is
  `8b20a08ebe0d6cea1a5e622f455fca5b44a840b9`. This amendment preserves the
  existing v1 freeze and tag.

## 7. Freeze, test, and reporting (future phases only)

After protocol approval and implementation, complete leakage checks and
development-only nested CV. Before opening the sealed test once, persist the
selected configs, feature definitions, seeds, fold/purge rules, source and
development-only data hashes, dependency versions, and code commit/tag. No
post-test tuning or re-selection is allowed.

At the later, explicitly authorized test phase, score the frozen models once
and report metrics with appropriately wide day-block confidence intervals.
Report the single-stock, short-history, data-vendor, no-trade-bar, and small
number-of-test-days limitations. Keep 1m to a short pipeline smoke test, not a
model-ranking experiment. Do not compare the old daily endpoint results as if
they were the same next-bar target.

## 8. Original approval questions

The following questions record the scope originally approved before v1
implementation:

1. Primary `W=12`, OHLC-only, `h=1`, with one-factor ablations `W={6,24}`,
   OHLC versus OHLCV+indicators, and `h={3,6}`.
2. Five outer folds of 20 dates, three nested inner folds of 20 dates, and a
   one-complete-date embargo for all tracks.
3. Six tuned configurations per fitted algorithm, five seeds for ANN/CNN and
   stochastic classic models, with the specified RMSE-based gate and
   day-block bootstrap.
4. XGBoost and RBF-SVR as the selected classic boosting/kernel families, with
   their dependencies isolated from the existing runtime.

The original v1 development runs and approved ablations are recorded in their
run artifacts. No v2 tuning is authorized until the user separately approves
Track A after the preparation work below is complete.

## 9. V2 development amendment — approved scope, tuning not yet authorized

This amendment records the approved v2 development protocol. Its timestamp is
**2026-11-05 18:28:26 +07:00**. Track A has not started. The associated
amendment commit is recorded in Git history; its code reference before this
amendment was `8b20a08ebe0d6cea1a5e622f455fca5b44a840b9`.

### 9.1 Purpose and firewall

Develop model version v2 within the approved 3–4 day window, with all tuning
restricted to development data. The existing v1 freeze, commit, and tag remain
unchanged. Do not read, score, plot, or otherwise use any sealed-test OHLCV or
labels to tune, select, or compare v2. The current `data/KBANK_5m.csv` ends on
2026-10-28; no date after 2026-10-20 is new relative to the five dates in the
freeze-v1 test inventory. If new post-2026-10-27 rows are later acquired for a
test, record the refreshed file's SHA-256 before opening any test values and
count only dates not present in freeze v1.

### 9.2 Frozen development acceptance gates

Use folds 1–4 only for v2 tuning and acceptance. Compute metrics on inverse-
transformed predicted close prices using the same eligible W12/h1 OHLC samples
and labels. Report pooled folds 1–4 and each fold, compared with naive and the
corresponding frozen v1 model results on those same folds. The v1 comparison is
reported as a reference; the predeclared numeric gates below are against naive.
Do not change these gates after observing any v2 tuning result.

**Full pass** requires all of:

1. Pooled RMSE / naive RMSE ≤ 0.88.
2. Pooled MAE / naive MAE ≤ 1.05.
3. RMSE is lower than naive in each of folds 1, 2, 3, and 4.

**Partial improvement, not a full pass:** pooled MAE / naive MAE ≤ 1.06 and
pooled RMSE / naive RMSE ≤ 0.90, when the full-pass gate is not met. Report
this category distinctly; it does not satisfy the full-pass gate.

### 9.3 Trial budget, seeds, and experiment log

The hard budget is **30 experiments total**. One experiment is one method/track
and one complete configuration evaluated across folds 1–4. Count every launch,
including failed, incomplete, repeated, and losing runs. Track C is one
experiment total and is reserved for applying the tick-rounding post-process
once to the best eligible A/B/D candidate selected without fold 5. Do not
exceed the budget. ANN/CNN methods use the existing seed set 0–4 (at least five
seeds); do not introduce new seeds to improve results.

`compare_intraday/experiment_log.csv` is append-only. It starts with a header
and no experiment records. Every attempted experiment must append one row,
including failed/incomplete runs, with these columns:

`id,timestamp,track,method,config,folds_used,rmse_by_fold,mae_by_fold,mase_by_fold,rmse_ratio_to_naive_by_fold,mae_ratio_to_naive_by_fold,mase_ratio_to_naive_by_fold,code_commit_hash,full_pass,partial_improvement,notes`

Use timezone-aware ISO-8601 timestamps. Store each per-fold metric/ratio field
as a JSON object keyed by fold number; use an empty JSON object when no fold
completed. Never edit, delete, or reorder a previous row. Record failures and
retries as new rows. The log is development-only and must not contain test
metrics or labels.

### 9.4 Reserved fold-5 confirmation

Fold 5 is excluded from all v2 tuning, comparison, and acceptance decisions.
Select candidate configurations using only inner folds contained within folds
1–4. After a v2 model/configuration is frozen, that model may be evaluated on
fold 5 **once**. Record that fold 5 was previously viewed for v1; therefore it
provides partial confirmation only, not an unseen confirmation set. Do not
revise a frozen v2 model from its fold-5 result.

### 9.5 Approved tracks only

No tracks beyond A–D may be added after observing results. All tracks retain
the W12/h1 OHLC primary track, the existing target, price-space metrics, and
fold 1–4 restriction:

- **A — Robust loss:** fit the approved regression method with L1 or Huber
  loss; record the exact loss and configuration before its trial.
- **B — Two-stage change/magnitude:** first estimate whether the next close
  changes; then estimate signed change magnitude for the change outcome and
  combine the stages into one predicted close. Fit every stage on its training
  partition only and record the exact configuration before its trial.
- **C — Tick rounding:** post-process, without refitting, the best candidate
  from A, B, or D selected using folds 1–4 only. Against that same candidate's
  unrounded predictions and on the same folds 1–4 samples, C passes its
  rounding-specific gate only if pooled MAE decreases by at least 5%, pooled
  RMSE increases by no more than 2%, and the rounded predictions still satisfy
  the full v2 gate in §9.2 against naive, including all four fold-level RMSE
  wins. These 5%/2% trade-off limits were set on 2026-11-05 18:28:26 +07:00,
  before any Track C result was observed. Track C counts as one experiment
  against the 30-experiment budget.
- **D — Causal features:** evaluate the predeclared direction of the latest
  price change, age since the latest change, time of day, and volume. Features
  must be computed from the current input window only, without future data or
  cross-session windows. Record the exact feature implementation/config before
  its trial.

Any remaining track-specific choices (including model size and the exact
configuration) must be written into the experiment log before that trial
starts. They may not expand the track definitions or exceed the total budget.

### 9.6 Stop conditions and sealed-test authorization

Stop v2 development as soon as any of these occurs:

1. All 30 experiments have been counted.
2. A full pass is achieved and the already-frozen v2 model completes its one
   allowed fold-5 confirmation.
3. The end of **2026-11-08 (Asia/Bangkok)** is reached.

Do not open sealed test while developing v2. After v2 is frozen, request
separate explicit approval before any sealed-test run. Any later test using
newly acquired data must follow §9.1 and the existing sealed-test firewall.

### 9.7 Rationale and traceability

This amendment was approved on **2026-11-05 18:28:26 +07:00** to define the v2
development gates, budget, log, track scope, fold-5 limitation, stop rules,
and data-refresh handling before tuning. Track C's 5% MAE reduction and 2% RMSE
maximum increase are pre-result thresholds and do not replace the full v2
acceptance gate. The v1 protocol, frozen configurations, commit, and tag are
not modified by this amendment.

### 9.8 Track A result and Track B decision gate

Recorded **2026-11-06 23:34:46 +07:00**, before Track B execution. Track A
completed six experiments on folds 1–4 only. Its inner-validation-selected
HuberRegressor, ANN-Huber, and CNN-Huber candidates all reduced pooled RMSE
versus naive and won RMSE in all four folds, but their pooled MAE/naive ratios
were approximately 1.118, 1.102, and 1.112 respectively. None met the full or
partial v2 gate because MAE remained above 1.06. The detailed folds, trial
configs, and code commit hashes are in the append-only experiment log and
`runs/compare_20261101_v1/track_a_v2/track_a_summary.json`. This result is a
record, not a change to the acceptance thresholds.

Track B is approved as one two-stage experiment, `B0101`, using only outer
folds 1–4 and the existing five seeds for any stochastic model (the declared
models below are deterministic). Its exact pre-run method is:

1. Stage 1 is a standardized logistic regression (`C=1.0`, `max_iter=1000`,
   `class_weight=None`) for `close[t+1] != close[t]`. On each outer fold, fit
   and score it on the three predeclared inner folds. Compare mean inner-fold
   ROC AUC with 0.55 and mean binary log-loss with a fold-specific constant
   probability equal to that inner training partition's change prevalence.
   Proceed only if mean AUC is at least 0.55 and mean log-loss is strictly
   lower than the prevalence baseline. If either condition fails, stop Track B
   without fitting/evaluating the magnitude stage; record the failed gate and
   its metrics. In that case the perfect-classifier oracle is not estimable
   under this stop rule and must be reported as not computed.
2. Only after Stage 1 passes, Stage 2 fits standardized Ridge (`alpha=1.0`) to
   the signed log-return on changed rows in each fit partition only. The hard
   decision predicts `close[t]` if change probability is below threshold;
   otherwise it uses the magnitude model's predicted return and transforms
   it to price. Choose one threshold from `{0.25, 0.35, 0.45, 0.50, 0.55,
   0.65, 0.75}` using pooled inner-validation squared close-price error only.
   Refit both stages on the outer training partition and apply that threshold
   unchanged to the outer validation fold. No outer-validation result may
   select a threshold or configuration.
3. If Stage 2 runs, report an oracle-change-detection reference by using the
   Stage 2 magnitude prediction only where the actual validation close
   changed and predicting `close[t]` otherwise. This is diagnostic only; it is
   not a deployable prediction or a model-selection input.

All data inputs for Track B must be restricted before the runner starts to
outer folds 1–4; assert this in code and do not load fold 5. Append the single
`B0101` experiment to `experiment_log.csv` immediately at completion, whether
the stage-1 gate passes, fails, or the run errors. Count this one experiment
against the existing 30-experiment budget (6 already used). The Track B runner
and its tests must be committed before execution. Do not open sealed-test data.
