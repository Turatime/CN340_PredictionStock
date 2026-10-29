# KBANK Task 1 runtime — development only

This implements the user-authorized MLP / 1D CNN experiments for 1m / 5m,
morning / two separate afternoon targets, strict / masked. No test loader is exposed.
`dataset.py` rejects sealed_test file opens through an audit hook and drops raw dates
>=2026-10-21 before numeric conversion. Existing split and strict audit remain intact.

- `dataset.py`: development builder, observed-only summaries, masked sequences, guards and causal checks.
- `models.py`: train-only preprocessing, small networks, chronological early stopping/refit within train.
- `training_plan.json`, `TRAINING_PLAN.md`: predeclared search/selection/budget controls.
- `verify_runtime.py`: checks builder, feature causality, scaler scope, label-independent predictions and paired supplementary inputs.
- `run_development.py`: baselines, limited tuning, folds where justified, all seeds, supplementary study and candidate locks.
- `verify_artifacts.py`: reloads every actual model/fold and recomputes saved validation predictions/scores without fitting.
- `finalize_locks.py`: freezes verified configs, policies, feature contracts, seeds, epochs and artifact hashes; no test scoring.
- `RESULTS_DEVELOPMENT.md`: human-readable findings and remaining decisions.

Run environment: Python 3.12.6 CPU, direct dependencies pinned in requirements-training.txt.
The local `.venv-train` inherits existing pandas/numpy; its actual versions are recorded in the run.
It does not alter the old project's Python dependencies.

Commands from repository root (PowerShell), using the existing environment:

```powershell
kbank/task1_session/.venv-train/Scripts/python.exe -B kbank/task1_session/runtime/verify_runtime.py
kbank/task1_session/.venv-train/Scripts/python.exe -B -u kbank/task1_session/runtime/run_development.py --run-id <NEW_UNIQUE_ID>
kbank/task1_session/.venv-train/Scripts/python.exe -B kbank/task1_session/runtime/verify_artifacts.py --run-id <NEW_UNIQUE_ID>
kbank/task1_session/.venv-train/Scripts/python.exe -B kbank/task1_session/runtime/finalize_locks.py --run-id <NEW_UNIQUE_ID>
```

Verification v2 already exists for this dataset source hash; do not overwrite it or rerun its creation command blindly.
The runner verifies that the dataset code hash matches the successful checks. If builder semantics change,
create a new verification output/version and update the gate deliberately before any new training.
Run IDs and trial directories are exclusive; existing artifacts are not overwritten.

All arrays, labels, models, cached environment and run outputs remain local/ignored.
Only documentation/config/audit was committed and pushed at checkpoint `9f25be3`.
Runtime code remains uncommitted as requested for the continuing experiment; each trial records that state
and references the archived original code snapshot. The logger-only correction after the first run is
recorded separately; training weights and validation scores were not changed.
