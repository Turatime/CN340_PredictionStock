"""Walk-forward with feature selection and tuning redone at the start of every fold.

For each stock, each period (folds 1-5 = the 184 dev days, and "live" = every day after
2026-10-28 with a known target, never used to choose anything):
  1. rows of the last SPAN days before the period start only
  2. per round: forward + backward feature selection (inner CV, 5-day embargo), then
     tune every model on the selected features (core.GRID), then the shrinkage toward
     naive (lambda, core.add_lambdas) of every model on the rounded inner-CV RMSE
  3. walk-forward through the period with the chosen window of that round
     (results/window/<tag>/chosen.json), refit every 5 days (live: every day)
  4. the same for one unified model of both rounds (core.stack: session flag, shared
     features, round-only features as session interactions), window = the longer one

Choice (set before running): among Ridge, RandomForest, HistGB, ANN, Ensemble x
(separate, unified), the lowest pooled ratio over folds 1-5, used only when
pooled ratio < 1 - SE (SE = fold-to-fold standard error); otherwise naive.

    python -m task1_ml.walkforward [--jobs 6] [--tag v2]   (windows: results/window/<tag>/chosen.json)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from advanc.ml.task1_session.features.build import GROUPS  # noqa: E402
from task1_ml import core as C  # noqa: E402
from task1_ml.features import RESEARCH_HIST, RESEARCH_TODAY  # noqa: E402

CHOICE_ARMS = C.PRIMARY + ["Ensemble"]


def group_of(feature: str, round_name: str) -> str:
    base = feature[2:] if feature.startswith("h_") else feature
    if base in RESEARCH_HIST or feature in RESEARCH_TODAY:
        return "research"
    for g, fs in GROUPS[round_name].items():
        if feature in fs:
            return g
    return "?"


def run_period(ticker: str, pid, pdays: list, step: int, windows: dict, max_feats: int = 15,
               corr_max: float | None = None, grid: str = "v2") -> tuple:
    g = C.GRIDS[grid]
    frames = {r: C.load_frame(ticker, r) for r in C.ROUNDS}
    start = pd.Timestamp(pdays[0])
    preds, sel, prm_log = [], {}, []

    def keep(frame, out, approach, prm):
        ev = frame[frame["date"].isin(pdays)]
        for arm, p in out.items():
            preds.append(pd.DataFrame({"ticker": ticker, "round": ev["round"].values, "approach": approach,
                                       "model": arm, "period": str(pid), "date": ev["date"].values,
                                       "close": ev["close"].values, "y_price": ev["y_price"].values, "pred": p}))
        prm_log.append({"ticker": ticker, "period": str(pid), "approach": approach, "params": prm})

    for r in C.ROUNDS:
        w = C.parse_window(windows[ticker][r])
        hist = C.recent(frames[r], start)
        feats = C.select_features(hist, C.candidates(r), w, max_feats=max_feats, corr_max=corr_max)
        sel[r] = feats
        prm = C.add_lambdas(hist, feats, {m: C.tune(hist, feats, m, w, g) for m in C.PRIMARY + ["StepLogit"]}, w)
        keep(frames[r], C.walk_forward(frames[r], feats, pdays, C.ARMS, w, prm, step), f"separate:{r}", prm)

    ws = [C.parse_window(windows[ticker][r]) for r in C.ROUNDS]
    wu = None if None in ws else max(ws)
    st, cols = C.stack(frames["morning"], frames["afternoon"], sel["morning"], sel["afternoon"])
    hist = C.recent(st, start)
    prm = C.add_lambdas(hist, cols, {m: C.tune(hist, cols, m, wu, g) for m in C.PRIMARY + ["StepLogit"]}, wu)
    keep(st, C.walk_forward(st, cols, pdays, C.ARMS, wu, prm, step), "unified", prm)
    print(f"{ticker} period {pid} done: {sel}", flush=True)
    return pd.concat(preds, ignore_index=True), {"ticker": ticker, "period": str(pid), **sel}, prm_log


def summarize(pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.assign(approach=pred["approach"].str.replace(r":.*", "", regex=True))
    rows = []
    for (t, r, a, m), g in pred.groupby(["ticker", "round", "approach", "model"]):
        dev = g[g["period"] != "live"]
        folds = [C.scores(x["y_price"], x["pred"], x["close"])["ratio"] for _, x in dev.groupby("period")]
        pooled = C.scores(dev["y_price"], dev["pred"], dev["close"])
        live = g[g["period"] == "live"]
        ls = C.scores(live["y_price"], live["pred"], live["close"]) if len(live) else {"rmse": np.nan, "ratio": np.nan, "n": 0}
        rows.append({"ticker": t, "round": r, "approach": a, "model": m, "dev_rmse": pooled["rmse"],
                     "dev_naive_rmse": pooled["naive_rmse"], "dev_ratio": pooled["ratio"], "se": C.one_se(folds),
                     **{f"fold{i}": v for i, v in enumerate(folds, 1)}, "live_rmse": ls["rmse"],
                     "live_ratio": ls["ratio"], "live_n": ls["n"]})
    return pd.DataFrame(rows)


def choose(summary: pd.DataFrame) -> dict:
    out = {}
    for (t, r), g in summary.groupby(["ticker", "round"]):
        c = g[g["model"].isin(CHOICE_ARMS)]
        ok = c[c["dev_ratio"] < 1 - c["se"]]
        if len(ok):
            b = ok.loc[ok["dev_ratio"].idxmin()]
            out.setdefault(t, {})[r] = {"use": b["model"], "approach": b["approach"], "dev_ratio": b["dev_ratio"],
                                        "se": b["se"], "live_ratio": b["live_ratio"], "live_n": int(b["live_n"])}
        else:
            b = c.loc[c["dev_ratio"].idxmin()]
            out.setdefault(t, {})[r] = {"use": "naive", "approach": "-", "best_tried": f"{b['model']} ({b['approach']})",
                                        "best_dev_ratio": b["dev_ratio"], "best_se": b["se"]}
    return out


def stable_table(selections: list) -> pd.DataFrame:
    rows = []
    for s in selections:
        if s["period"] == "live":
            continue
        for r in C.ROUNDS:
            for f in s[r]:
                rows.append({"ticker": s["ticker"], "round": r, "feature": f})
    t = pd.DataFrame(rows)
    if t.empty:
        return pd.DataFrame(columns=["ticker", "round", "feature", "group", "n_folds"])
    t = t.groupby(["ticker", "round", "feature"]).size().rename("n_folds").reset_index()
    t["group"] = [group_of(f, r) for f, r in zip(t["feature"], t["round"])]
    return t.sort_values(["ticker", "round", "n_folds"], ascending=[True, True, False])


def plot_summary(summary: pd.DataFrame, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for ax, ((t, r), g) in zip(axes.ravel(), summary.groupby(["ticker", "round"])):
        g = g[g["model"] != "naive"]
        labels, x = [], 0
        for a, col in (("separate", "tab:blue"), ("unified", "tab:orange")):
            for _, row in g[g["approach"] == a].iterrows():
                ax.bar(x, row["dev_ratio"], yerr=row["se"], color=col, alpha=0.8, capsize=3)
                labels.append(f"{row['model']}\n{a[:3]}")
                x += 1
        ax.axhline(1.0, color="black", lw=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_title(f"{t} {r}")
        ax.set_ylim(0.85, 1.25)
    axes[0, 0].set_ylabel("RMSE / naive (5 folds, ±1 SE)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--windows-tag", default=None, help="read windows from results/window/<this> (default: --tag)")
    ap.add_argument("--max-feats", type=int, default=15)
    ap.add_argument("--corr-max", type=float, default=None)
    ap.add_argument("--grid", choices=list(C.GRIDS), default="v2")
    ap.add_argument("--tickers", nargs="+", default=list(C.TICKERS))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--step", type=int, default=C.STEP, help=f"days between refits for folds 1-5 (default: {C.STEP})")
    a = ap.parse_args()
    windows = {t: {r: v["window"] for r, v in d.items()}
               for t, d in json.loads((C.RESULTS / "window" / (a.windows_tag or a.tag) / "chosen.json").read_text()).items()}
    OUT = C.RESULTS / "walkforward" / a.tag
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {(t, r): C.load_frame(t, r) for t in C.TICKERS for r in C.ROUNDS}
    days = C.eval_days(list(frames.values()))
    folds = C.make_folds(days)
    live = sorted(set.intersection(*[set(f.loc[f["date"] > C.END_DEV, "date"]) for f in frames.values()]))
    periods = [(i, f, a.step) for i, f in enumerate(folds, 1)] + ([("live", live, 1)] if live else [])
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(run_period, t, pid, pdays, step, windows, a.max_feats, a.corr_max, a.grid)
                for t in a.tickers for pid, pdays, step in periods]
        res = [f.result() for f in futs]
    pred = pd.concat([x[0] for x in res], ignore_index=True)
    selections = [x[1] for x in res]
    params = [p for x in res for p in x[2]]
    pred.to_csv(OUT / "predictions.csv", index=False)
    summary = summarize(pred)
    summary.to_csv(OUT / "summary.csv", index=False)
    stable = stable_table(selections)
    stable.to_csv(OUT / "features_by_fold.csv", index=False)
    stable_json = {t: {r: list(stable[(stable.ticker == t) & (stable["round"] == r) & (stable.n_folds >= 3)]["feature"])
                       for r in C.ROUNDS} for t in a.tickers}
    (OUT / "stable.json").write_text(json.dumps(stable_json, indent=2))
    (OUT / "selections.json").write_text(json.dumps(selections, indent=2, default=str))
    (OUT / "params.json").write_text(json.dumps(params, indent=2, default=str))
    choice = choose(summary)
    settings = {"max_feats": a.max_feats, "corr_max": a.corr_max, "grid": a.grid,
                "windows_from": a.windows_tag or a.tag, "step": a.step}
    (OUT / "choice.json").write_text(json.dumps({"windows": windows, "settings": settings, "choice": choice},
                                                indent=2, default=str))
    plot_summary(summary, OUT / "summary.png")
    print(json.dumps(choice, indent=2, default=str))


if __name__ == "__main__":
    main()
