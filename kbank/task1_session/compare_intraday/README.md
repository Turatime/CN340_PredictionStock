# Intraday model comparison

This is a new, separate implementation for the approved next-5m-bar comparison.
It does not modify the reviewed daily-endpoint experiment in `runtime/`.

Dataset creation, quality reporting, and leakage checks are complete. Training
is authorized one model group at a time; stop and report after each group.

## Run

From the repository root, with the existing task Python environment:

```powershell
kbank\task1_session\.venv-train\Scripts\python.exe -B -m unittest discover -s kbank\task1_session\compare_intraday -p "test_*.py"
kbank\task1_session\.venv-train\Scripts\python.exe -B kbank\task1_session\compare_intraday\build_dataset.py
```

The builder creates the exclusive artifact directory
`kbank/task1_session/runs/compare_20261101_v1/`. It refuses to overwrite an
existing run, writes only a pre-cutoff development snapshot and generated
artifacts, verifies the source SHA-256 before/after, and does not write to the
source CSV. Do not refresh or replace `data/KBANK_5m.csv` during a run.

The dataset includes the approved OHLC window/horizon tracks and the
OHLCV-feature primary ablation. It admits only exact observed bars within the
two continuous sessions, does not fill gaps, and filters timestamps at the
test cutoff before parsing OHLCV values. The checks exercise target/horizon
causality, cutoff exclusion, unique sample keys, fold embargo, and
train-only scaler scope.

`DATA_QUALITY_REPORT.md`, `data_quality.json`, `date_quality.csv`,
`absent_session_timestamps.csv`, `fold_counts.csv`, `LEAKAGE_CHECKS.json`, and
`provenance.json` document the generated artifacts.

## Baseline evaluation

After confirming the source hash, protocol, and primary-track counts, run the
fixed baseline group:

```powershell
kbank\task1_session\.venv-train\Scripts\python.exe -B kbank\task1_session\compare_intraday\run_baselines.py
```

The runner writes an exclusive `baseline_v1/` subdirectory with training
provenance, per-fold metrics, and outer-fold predictions. It evaluates only the
pre-cutoff `W=12`, `h=1`, OHLC track. It does not train a fitted model or read
test labels/metrics. Do not start a later model group until baseline results
have been reviewed.

## Classical ML evaluation

The approved protocol specifies Ridge, Lasso, Random Forest, XGBoost, and
RBF-SVR; it does not specify LightGBM. Install the pinned dependencies into the
isolated training environment with:

```powershell
kbank\task1_session\.venv-train\Scripts\python.exe -m pip install -r kbank\task1_session\requirements-training.txt
```

Once the runtime estimate is confirmed to fit the six-hour limit, run the
frozen six-config nested-CV primary track:

```powershell
kbank\task1_session\.venv-train\Scripts\python.exe -B kbank\task1_session\compare_intraday\run_classic_ml.py
```

This runner records exact installed package versions, hashes, selected inner
configurations, seed-level and mean outer predictions, per-fold metrics, and
unchanged-close/naive-zero-error rates in an exclusive `classic_ml_v1/` run
directory. It refuses to overwrite an existing attempt or run if the source,
protocol, configuration, or requirements hash differs.

Supplemental diagnostics on the completed classic run can be generated without
refitting:

```powershell
kbank\task1_session\.venv-train\Scripts\python.exe -B kbank\task1_session\compare_intraday\analyze_classic_diagnostics.py
```

## ANN/CNN evaluation

The recorded protocol amendment explains why RMSE and MAE/MASE can disagree
when many prices are unchanged. Keep the approved primary `W=12`, `h=1`, OHLC
track and six configurations per family. The nested runner uses five seeds and
early-stops on inner validation price RMSE only; it selects a refit epoch count
from the inner folds and never early-stops on outer validation.

```powershell
kbank\task1_session\.venv-train\Scripts\python.exe -m pip install -r kbank\task1_session\requirements-training.txt
kbank\task1_session\.venv-train\Scripts\python.exe -B kbank\task1_session\compare_intraday\run_neural.py
```

The runner writes separate ANN and CNN per-fold reports, selected inner
configurations, seed-level and mean outer predictions, and run provenance.
It refuses to overwrite an existing neural run.

## Predeclared ablations

The approved exploratory tracks are run one at a time with the same outer/inner
folds, embargo, six-config budgets, five ANN/CNN seeds, and train-only
preprocessing. Each track writes to its own exclusive directory under
`runs/compare_20261101_v1/ablations/` and does not read sealed-test labels.
Finish and review one track before starting the next:

```powershell
kbank\task1_session\.venv-train\Scripts\python.exe -B kbank\task1_session\compare_intraday\run_ablation_track.py --track w24_h1_ohlc
```

The other predeclared track identifiers are `w12_h1_ohlcv` and
`w12_h3_ohlc`. Do not launch another identifier until the current track's
`ABLATION_RESULTS.md` and `provenance.json` have been reviewed.

An interrupted track may be continued only with `--resume`; the runner verifies
the recorded source/data hashes and completed stage row counts before reusing
artifacts, and refuses to overwrite partial stage files:

```powershell
kbank\task1_session\.venv-train\Scripts\python.exe -B kbank\task1_session\compare_intraday\run_ablation_track.py --track w12_h3_ohlc --resume
```
