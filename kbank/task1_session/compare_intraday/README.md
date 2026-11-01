# Intraday model comparison

This is a new, separate implementation for the approved next-5m-bar comparison.
It does not modify the reviewed daily-endpoint experiment in `runtime/`.

The current authorized stage is dataset creation, quality reporting, and
leakage checks only. It must stop before any model is trained.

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
`provenance.json` document the generated artifacts. No model, test metric, or
test-label report is produced in this stage.
