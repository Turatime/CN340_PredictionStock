"""Run Task 1 (session close) for both rounds and write results/SUMMARY.md.

Each round uses the interval and feature groups picked by `compare.py`
(results/compare/pick.json) unless config.PICK_OVERRIDE names them; without either it
uses 1h and every group.

    python -m advanc.ml.task1_session.run            # full grids (about 30 minutes)
    python -m advanc.ml.task1_session.run --fast     # small grids, for checking the code
"""
from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

from advanc.ml.task1_session.config import LIVE_METHOD, PICK_OVERRIDE, RESULTS_DIR, ROUNDS, SEND_NAIVE, TICKER
from advanc.ml.task1_session.features.build import ALL_GROUPS
from advanc.ml.task1_session.pipeline import run_round, summary_markdown

PICK = RESULTS_DIR / "compare" / "pick.json"


def setting(round_name: str):
    if round_name in PICK_OVERRIDE:
        o = PICK_OVERRIDE[round_name]
        return o["interval"], tuple(o["groups"])
    if not PICK.exists():
        return "1h", ALL_GROUPS
    p = json.loads(PICK.read_text())[round_name]
    return p["interval"], tuple(p["groups"])


def _run(args):
    round_name, fast = args
    warnings.filterwarnings("ignore")
    interval, groups = setting(round_name)
    r = run_round(round_name, interval, groups, fast=fast)
    path = RESULTS_DIR / round_name / "chosen_model.json"
    chosen = json.loads(path.read_text())
    chosen["send"] = "naive" if round_name in SEND_NAIVE else "model"
    chosen["send_reason"] = SEND_NAIVE.get(round_name, "picked on val in results/compare")
    chosen["live_method"] = LIVE_METHOD.get(round_name)
    path.write_text(json.dumps(chosen, indent=2, default=str))
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", nargs="+", default=list(ROUNDS), choices=list(ROUNDS))
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args(argv)
    with ProcessPoolExecutor(max_workers=len(args.rounds)) as ex:
        results = list(ex.map(_run, [(r, args.fast) for r in args.rounds]))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    send = "".join(f"- {r}: send **{'naive' if r in SEND_NAIVE else 'model'}**"
                   + (f" ({SEND_NAIVE[r]})" if r in SEND_NAIVE else "") + "\n" for r in args.rounds)
    (RESULTS_DIR / "SUMMARY.md").write_text(
        f"# {TICKER} Task 1 session close: results{' (--fast)' if args.fast else ''}\n\n"
        "Written by `run.py`. RMSE in baht. `test_vs_naive` < 1 = better than naive. "
        "`test_exact_hit` = forecast rounded to the SET tick equals the real price.\n\n"
        + send + "\n" + summary_markdown(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
