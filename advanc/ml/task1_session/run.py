"""Run Task 1 (session close) for both rounds and write results/SUMMARY.md.

    python -m advanc.ml.task1_session.run            # full grids (a few minutes)
    python -m advanc.ml.task1_session.run --fast     # small grids, for checking the code
"""
from __future__ import annotations

import argparse
import warnings

from advanc.ml.task1_session.config import RESULTS_DIR, ROUNDS, TICKER
from advanc.ml.task1_session.pipeline import run_round, summary_markdown


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", nargs="+", default=list(ROUNDS), choices=list(ROUNDS))
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    results = [run_round(r, fast=args.fast) for r in args.rounds]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "SUMMARY.md").write_text(
        f"# {TICKER} Task 1 session close: results{' (--fast)' if args.fast else ''}\n\n"
        "Written by `run.py`. RMSE in baht. `test_vs_naive` < 1 = better than naive. "
        "`test_exact_hit` = forecast rounded to the SET tick equals the real price.\n\n"
        + summary_markdown(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
