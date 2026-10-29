"""Which interval and which feature groups work best, scored on the same test days.

Study A: last 20 days test, 20 val; every interval (1m has too few days and is reported as such).
Study B: last 60 days test, 60 val; 5m, 15m, 30m, 1h with all groups, plus 1h with one group
         added at a time to the base features (what each group adds).

The winner of each round is picked on val RMSE in study B, never on test.

    python -m advanc.ml.task1_session.compare [--fast] [--jobs 3] [--intervals 1m 5m]

--intervals reruns only those settings and keeps the other rows of results/compare/compare.csv.
"""
from __future__ import annotations

import argparse
import json
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from advanc.ml.task1_price.evaluation.report import md_table  # noqa: E402
from advanc.ml.task1_session.config import INTERVALS, RESULTS_DIR, ROUNDS, TICKER  # noqa: E402
from advanc.ml.task1_session.features.build import ALL_GROUPS  # noqa: E402
from advanc.ml.task1_session.pipeline import run_round  # noqa: E402

OUT = RESULTS_DIR / "compare"
STUDIES = {
    "A": {"n_test": 20, "n_val": 20,
          "settings": [(iv, ALL_GROUPS) for iv in INTERVALS]},
    "B": {"n_test": 60, "n_val": 60,
          "settings": [(iv, ALL_GROUPS) for iv in ("5m", "15m", "30m", "1h")]
          + [("1h", ("base",)), ("1h", ("base", "detail")), ("1h", ("base", "market")), ("1h", ("base", "world"))]},
}


def _job(args):
    study, rnd, interval, groups, n_test, n_val, fast = args
    warnings.filterwarnings("ignore")
    name = f"{interval}_{'+'.join(groups)}"
    out = OUT / study / name / rnd
    lines = []
    try:
        r = run_round(rnd, interval, groups, n_test, n_val, out=out, fast=fast, log=lines.append)
    except Exception as e:  # not enough data for this interval, etc.
        (OUT / study / name).mkdir(parents=True, exist_ok=True)
        (OUT / study / name / f"{rnd}_error.txt").write_text(traceback.format_exc())
        return {"study": study, "round": rnd, "interval": interval, "groups": "+".join(groups), "error": str(e)}
    (out / "run.log").write_text("\n".join(map(str, lines)))
    s = r["scores"].set_index("model")
    best = r["best"]
    return {"study": study, "round": rnd, "interval": interval, "groups": "+".join(groups),
            "train_days": len(r["split"].train_days), "model": best, "n_features": len(r["features"]),
            "val_rmse": s.loc[best, "val_rmse"], "val_naive": s.loc["naive", "val_rmse"],
            "test_rmse": s.loc[best, "test_rmse"], "test_naive": s.loc["naive", "test_rmse"],
            "test_naive_raw": s.loc["naive_raw", "test_rmse"],
            "test_vs_naive": s.loc[best, "test_rmse"] / s.loc["naive", "test_rmse"],
            "dm_p": r["dm"]["p_value"], "test_exact_hit": s.loc[best, "test_exact_hit"],
            "test_dir_acc": s.loc[best, "test_dir_acc"], "features": ", ".join(r["features"]),
            "checks_failed": ", ".join(c["check"].split()[0] for c in r["checks"] if not c["passed"]) or "none"}


def _plot(df: pd.DataFrame, study: str, path):
    d = df[(df["study"] == study) & df["test_rmse"].notna()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, rnd in zip(axes, ROUNDS):
        x = d[d["round"] == rnd]
        labels = x["interval"] + "\n" + x["groups"].str.replace("+", "\n", regex=False)
        ax.bar(range(len(x)), x["val_rmse"] / x["val_naive"], 0.4, label="val", color="#9ecae1")
        ax.bar([i + 0.4 for i in range(len(x))], x["test_vs_naive"], 0.4, label="test", color="#3182bd")
        ax.axhline(1.0, color="grey", ls="--", lw=1, label="naive")
        ax.set_xticks([i + 0.2 for i in range(len(x))])
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylim(0.85, 1.1)
        ax.set_ylabel("RMSE / naive RMSE (lower is better)")
        ax.set_title(f"{rnd} round")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{TICKER} session close, study {study}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--studies", nargs="+", default=list(STUDIES))
    ap.add_argument("--intervals", nargs="+", default=None, choices=list(INTERVALS))
    args = ap.parse_args(argv)
    jobs = [(st, rnd, iv, g, STUDIES[st]["n_test"], STUDIES[st]["n_val"], args.fast)
            for st in args.studies for iv, g in STUDIES[st]["settings"] for rnd in ROUNDS
            if args.intervals is None or iv in args.intervals]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        rows = list(ex.map(_job, jobs))
    df = pd.DataFrame(rows)
    if args.intervals is not None and (OUT / "compare.csv").exists():
        old = pd.read_csv(OUT / "compare.csv")
        key = ["study", "round", "interval", "groups"]
        old = old[~old.set_index(key).index.isin(df.set_index(key).index)]
        df = pd.concat([old, df], ignore_index=True)
        order = {(st, iv, "+".join(g)): i for st in STUDIES for i, (iv, g) in enumerate(STUDIES[st]["settings"])}
        df["_o"] = [order.get((r.study, r.interval, r.groups), 99) for r in df.itertuples()]
        df = df.sort_values(["study", "round", "_o"]).drop(columns="_o").reset_index(drop=True)
    if "error" not in df:
        df["error"] = None
    if "val_rmse" not in df:
        df["val_rmse"] = float("nan")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "compare.csv", index=False)

    lines = [f"# {TICKER} session close: interval and feature comparison{' (--fast)' if args.fast else ''}", "",
             "Written by `compare.py`. Every setting in a study is scored on the same val and test days. "
             "`test_vs_naive` < 1 = better than naive (naive = last price, minus the dividend on an XD day). "
             "`dm_p` = one-sided Diebold-Mariano p-value vs naive on test.", ""]
    cols = ["interval", "groups", "train_days", "model", "n_features", "val_rmse", "val_naive", "test_rmse",
            "test_naive", "test_vs_naive", "dm_p", "test_exact_hit", "checks_failed"]
    for st in args.studies:
        for rnd in ROUNDS:
            x = df[(df["study"] == st) & (df["round"] == rnd)]
            lines += [f"## Study {st} ({STUDIES[st]['n_test']} test days), {rnd} round", ""]
            ok = x[x["error"].isna()]
            if len(ok):
                lines += [md_table(ok[cols].reset_index(drop=True)), ""]
            for _, e in x[x["error"].notna()].iterrows():
                lines.append(f"- {e['interval']} {e['groups']}: not run ({e['error']})")
            lines.append("")
        _plot(df, st, OUT / f"study_{st}.png")
    if "B" in args.studies:
        pick = {}
        for rnd in ROUNDS:
            x = df[(df["study"] == "B") & (df["round"] == rnd) & df["val_rmse"].notna()].sort_values("val_rmse")
            best = x.iloc[0]
            beats = best["val_rmse"] < best["val_naive"]
            pick[rnd] = {"interval": best["interval"], "groups": best["groups"].split("+"), "model": best["model"],
                         "use_model": bool(beats), "val_rmse": best["val_rmse"], "val_naive": best["val_naive"],
                         "test_rmse": best["test_rmse"], "test_naive": best["test_naive"], "dm_p": best["dm_p"]}
            lines += [f"**Pick for the {rnd} round (lowest val RMSE in study B):** {best['interval']} "
                      f"{best['groups']} {best['model']}, val {best['val_rmse']:.3f} vs naive {best['val_naive']:.3f}"
                      + ("" if beats else " (does not beat naive on val: send naive)"), ""]
        (OUT / "pick.json").write_text(json.dumps(pick, indent=2, default=str))
    (OUT / "COMPARE.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
