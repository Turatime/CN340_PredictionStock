"""Run ADVANC ML Task 1 (price 15 minutes ahead) end to end.

    ~/.venvs/cn340-cnn/bin/python advanc/ml/task1_price/run.py            # 1m + 5m + compare + cross
    ~/.venvs/cn340-cnn/bin/python advanc/ml/task1_price/run.py --interval 5m
    ~/.venvs/cn340-cnn/bin/python advanc/ml/task1_price/run.py --fast     # small grids, quick check

Results go to advanc/ml/task1_price/results/, and the result sections of the
README files are rewritten from the new numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from advanc.ml.task1_price.config import HORIZON_MIN, RESULTS_DIR, TASK_DIR, TICKER  # noqa: E402
from advanc.ml.task1_price.evaluation.report import md_table, replace_block  # noqa: E402
from advanc.ml.task1_price.models.factory import MODEL_NAMES  # noqa: E402
from advanc.ml.task1_price.pipeline import compare_intervals, cross_experiment, run_interval  # noqa: E402


def _summary_md(res, compare=None, main=None, cross=None) -> str:
    parts = []
    for iv, r in res.items():
        s = r.scores[["model", "train_rmse", "val_rmse", "test_rmse", "test_mae", "test_dir_acc", "test_vs_naive"]]
        parts += [f"### {iv}", "", f"Split: {r.split.describe()}", "",
                  f"Features ({len(r.features)}, chosen by {r.selection.chosen_from} selection): "
                  + ", ".join(f"`{x}`" for x in r.features), "",
                  md_table(s), "",
                  f"Picked on val: **{r.best_model}**. Checks: "
                  + ", ".join(f"{c['check'].split(' ')[0]} {'pass' if c['passed'] else 'FAIL'}" for c in r.checks), ""]
    if compare is not None:
        parts += ["### 1m vs 5m on the same timestamps (every 5 minutes)", "", md_table(compare), "",
                  f"Main interval (lower val RMSE): **{main}**", ""]
    if cross is not None:
        parts += [f"### {main} with features from the other interval", "", md_table(cross.drop(columns="split")), "",
                  f"Split: {cross['split'].iloc[0]}", ""]
    return "\n".join(parts)


def _tuning_md(res) -> str:
    rows = []
    for iv, r in res.items():
        for name in MODEL_NAMES:
            t = r.tuning[name]
            best = t[t["chosen_1se"]].iloc[0]
            rows.append({"interval": iv, "model": name,
                         "chosen params (1-SE rule)": ", ".join(f"{k}={v}" for k, v in r.best_params[name].items()),
                         "cv_rmse": float(best["cv_rmse"]), "lowest cv_rmse": float(t["cv_rmse"].min()),
                         "fit_rmse": float(best["fit_rmse"]), "combos tried": len(t)})
    import pandas as pd
    return md_table(pd.DataFrame(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"{TICKER} ML Task 1: price {HORIZON_MIN} minutes ahead")
    ap.add_argument("--interval", choices=["1m", "5m", "both"], default="both")
    ap.add_argument("--fast", action="store_true", help="small tuning grids (smoke test)")
    ap.add_argument("--no-cross", action="store_true", help="skip the cross-interval feature experiment")
    ap.add_argument("--no-readme", action="store_true", help="do not rewrite the README result sections")
    args = ap.parse_args(argv)

    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    intervals = ["1m", "5m"] if args.interval == "both" else [args.interval]
    res = {iv: run_interval(iv, fast=args.fast) for iv in intervals}

    compare = main_iv = cross = None
    if len(res) == 2:
        main_iv, compare = compare_intervals(res)
        if not args.no_cross:
            cross = cross_experiment(main_iv, res)

    summary = _summary_md(res, compare, main_iv, cross)
    (RESULTS_DIR / "SUMMARY.md").write_text(f"# {TICKER} ML Task 1 results\n\n{summary}\n", encoding="utf-8")
    (RESULTS_DIR / "run_info.json").write_text(json.dumps(
        {"intervals": intervals, "fast": args.fast, "seconds": round(time.time() - t0, 1),
         "main_interval": main_iv}, indent=2))
    if not args.no_readme and not args.fast and len(res) == 2:
        replace_block(TASK_DIR / "README.md", "RESULTS", summary)
        replace_block(TASK_DIR / "tuning" / "README.md", "TUNING", _tuning_md(res))
    print(f"\ndone in {time.time() - t0:.0f}s -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
