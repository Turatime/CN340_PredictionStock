"""Run Task 1 (session close) for both rounds and write results/SUMMARY.md.

Each round uses the interval and feature groups picked by `compare.py`
(results/compare/pick.json); without it, 1h and every group. This is the study before the
clean split of 2026-10-29: what is sent live comes from finalists.py.

    python -m advanc.ml.task1_session.run            # full grids (about 30 minutes)
    python -m advanc.ml.task1_session.run --fast     # small grids, for checking the code
"""
from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

from advanc.ml.task1_session.config import RESULTS_DIR, ROUNDS, TICKER
from advanc.ml.task1_session.features.build import ALL_GROUPS
from advanc.ml.task1_session.pipeline import run_round, summary_markdown

PICK = RESULTS_DIR / "compare" / "pick.json"


def setting(round_name: str):
    if not PICK.exists():
        return "1h", ALL_GROUPS
    p = json.loads(PICK.read_text())[round_name]
    return p["interval"], tuple(p["groups"])


def _run(args):
    round_name, fast = args
    warnings.filterwarnings("ignore")
    interval, groups = setting(round_name)
    r = run_round(round_name, interval, groups, fast=fast)
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", nargs="+", default=list(ROUNDS), choices=list(ROUNDS))
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args(argv)
    with ProcessPoolExecutor(max_workers=len(args.rounds)) as ex:
        results = list(ex.map(_run, [(r, args.fast) for r in args.rounds]))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "SUMMARY.md").write_text(
        f"# {TICKER} Task 1 session close: results{' (--fast)' if args.fast else ''}\n\n"
        "Written by `run.py`. RMSE in baht. `test_vs_naive` < 1 = better than naive. "
        "`test_exact_hit` = forecast rounded to the SET tick equals the real price.\n\n"
        "This is the study before the clean split; what is sent live is results/live/config.json.\n\n"
        + summary_markdown(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
