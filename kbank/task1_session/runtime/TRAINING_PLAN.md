# KBANK development-only training plan v1

Authorized scope: build datasets and compare small MLP / 1D CNN, 1m / 5m,
strict / masked, morning / afternoon. User explicitly authorized these experiments;
the earlier proposal files remain unchanged as audit history. No test access.

The afternoon continuous-close and feed-day-end proxies are separate tasks. Never
select their meaning from scores. Neither is asserted to be official auction close.
Keep candidate locks per policy, target definition and protocol; do not rank raw
scores across policies whose eligible dates differ, or full-history versus common.

Fixed windows: previous observed trading date P [15:30,16:30), current M
[11:30,12:30); start-stamped bars require bar end <= window end. Morning uses P,
afternoon uses P+M. No lookback tuning; durations match across frequencies.
Raw reads discard dates >=2026-10-21 before numeric OHLCV conversion. The runtime
never opens sealed_test or any prior labels file, nor generates test eligibility.

Builder checks original endpoint/cross-frequency guards against development raw
observations. Input gaps use exactly the existing A/B policy. No label/base imputation.
One day per round, no synthetic label/window multiplication. No input from 1h.

Fixed per-block ANN summaries: first-open/base, last-close/base, observed-range/base,
observed close location, partial RV on adjacent observed returns, valid-return-pair
fraction, log observed-volume sum, log observed-volume mean, observed last-15-minute
volume share, coverage, longest gap fraction, endpoint freshness. Calendar sin/cos
is appended. Undefined feature values get train-only mean imputation plus a valid
mask. Extrema/volume/RV are explicitly observed/partial, never asserted complete.

CNN channels: base-relative OHLC, log1p observed volume, price observed mask,
volume observed mask, age/5 minutes, position within block. Price gaps use last
observed close within the block; unknown volume is neutral only after train-only
scaling. P/M encoded separately by a shared Conv1D (15-minute kernel: 15 slots for
1m / 3 slots for 5m), ReLU, pointwise Conv1D, masked global pooling, small output
head. Calendar added to the head. Primary CNN is not an image CNN.

Target is base-relative return bps, normalized using train only. Score price RMSE.
Naive is the exact base for each row, including the same target/date cohort.
Two configurations per family (width 4/8), identical maximum epochs, seeds 0/1/2.
No dropout, no random internal validation, no best-seed picking. CPU thread count 1.
Search budget: 900 seconds total including supplementary phase, max 180 actual
seed trials, no score-dependent budget extension. Environment setup is outside the
search budget. Exact controls and stop rule are in training_plan.json.

Train>=60: two expanding folds, fit/score lengths 32/10 and 50/10. Config selected
by mean price RMSE across train folds and seeds, main validation chooses finalists.
Train>=32: early stopping uses last 8 train days (at least 24 earlier fit days),
then refits on all train for the chosen epoch count with fresh preprocessing.
Small cohorts: fixed 120 epochs, no artificial tiny folds or early-stopping split.
Main-validation config selection on tiny cohorts is exploratory and optimistic.
No configuration selected with missing train/validation or incomplete seed set.

Save every seed/config trial: train/validation daily predictions including naive,
scores, feature/config/date details, fold results, torch model, preprocessing,
epochs/loss trace and elapsed time. Byte-identical cohorts may reuse completed
results across protocol/policy, explicitly recorded as aliases, not new evidence.

Before test, select the best neural diagnostic within each comparable validation
track; promote over naive only if mean ensemble RMSE improves, every seed beats
naive, and both chronological validation halves (>=2 days each) improve. This is a
conservative heuristic, not a significance test or proof of stability.

Supplementary phase: for each common-date selected neural finalist, add the other
frequency's block summaries only, one fixed config, all seeds; compare paired
against its already fitted primary-only control on exactly the same train/val
dates. No stacking. For full-history cohorts without complete other-frequency
coverage, skip this phase explicitly; do not silently shrink/retrain the cohort.
Select primary/augmented on validation within the same track, still allow naive.

Artifacts go in a new, exclusive runs/<timestamp>/ directory. Lock actual saved
models/configs without a train+validation refit; the recorded validation score
belongs to those train-only models. Capture HEAD, git status/diff, source snapshots,
dependency versions, source hashes and dirty/untracked state for every run/trial.
No additional automatic commit/push after the requested documentation checkpoint.
