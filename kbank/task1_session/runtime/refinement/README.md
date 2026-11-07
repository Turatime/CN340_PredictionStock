# Limited v2 refinement

Start with [ผลสรุป](../../runs/dev_20261029_v2/FINDINGS.md).
Artifacts are in `kbank/task1_session/runs/dev_20261029_v2/`.

- `audit_previous.py`: read-only audit of existing trials/seeds/daily errors, scalers and gate; creates the new run directory exclusively.
- `PLAN.md`, `refinement_plan.json`: hypotheses, exactly two variants, seeds, timing/trial caps and unchanged gate, recorded before fitting.
- `residual_models.py`: zero-centered residual / zero-head initialization, optional compact width and output penalty; v1 models remain unchanged.
- `run_refinement.py`: same-day array assertions against v1, bounded train/validation fits, CV, aliases, paired comparisons and baseline retention.
- `verify_and_report.py`: reload weights/preprocessing, recheck fold scope/selection/gate and baseline hashes, write final comparison and lock.

Execution order (Python 3.12 environment `.venv-train`, repo root): audit_previous.py →
run_refinement.py --preflight → run_refinement.py → verify_and_report.py.
Run IDs are exclusive. Do not rerun these creation commands over existing artifacts;
a later study needs a new run ID/plan. No command evaluates test or changes the split.

Training source snapshot and commit are in the new run provenance; postprocessing records
its own script hash. The final authoritative candidate lock is configuration_lock_refinement_v2.json.
The intermediate v1 lock is preserved; final reconciliation always retains every valid original
baseline even if a future budget-limited search cannot fit its new counterpart. No gate relaxation.

The existing validation was reused adaptively. No independent-evidence claim, supplementary
frequency experiment or stacking is included. All trial artifacts are ignored by git.
