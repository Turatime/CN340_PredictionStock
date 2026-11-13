"""Step A: how many past days should the CNN train on? Same 184 days and 5 folds as
task1_ml/window.py, ADVANC and KBANK, morning and afternoon.

Everything is fixed except the window W: default CandleCNN (= SmallCNN), 30 bars of 5m,
lr 1e-3, 3 seeds. Each fold is forecast in blocks of 20 days; each block is fitted on the
W target days before it (holdout = last 20% of them, for early stopping and lambda).
W = 20, 40, 60, 80, 125 trading days and "all" (every 5m day before the block, 135 to 315).

Pick (same rule as ML): the W with the lowest pooled ratio (RMSE / naive RMSE, price with
lambda, rounded to tick). Also kept: the shortest W within 1 SE of it (`window_1se`), and
the ratio of the raw CNN (lambda = 1).

    python -m task1_cnn.window [--jobs 7] [--fast]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from task1_cnn import data as D  # noqa: E402
from task1_cnn import engine as E  # noqa: E402
from task1_cnn.model import Config  # noqa: E402
from task1_ml import core as C  # noqa: E402

WINDOWS = [20, 40, 60, 80, 125, None]
BLOCK = 20
OUT = Path(__file__).resolve().parent / "results" / "window"


def label(w) -> str:
    return "all" if w is None else str(w)


def _task(ticker, round_name, w, fold, block, seeds, max_epochs, part):
    import torch
    torch.set_num_threads(1)
    if part.exists():
        return pd.read_csv(part, parse_dates=["date"])
    t0 = time.time()
    r = E.run_block(ticker, round_name, Config(max_epochs=max_epochs), w, block, seeds)
    p = r["pred"].assign(ticker=ticker, round=round_name, window=label(w), fold=fold,
                         epochs="/".join(map(str, r["epochs"])), fit_days=r["fit_days"],
                         holdout_days=r["holdout_days"], train_images=r["train_images"], secs=round(time.time() - t0, 1))
    p.to_csv(part, index=False)
    return p


def score(pred: pd.DataFrame, folds: list) -> pd.DataFrame:
    """Rows (ticker, round, window, arm, fold, rmse, naive_rmse, ratio, n) for arm cnn (lambda) and cnn_raw."""
    out = []
    for (t, r, w), g in pred.groupby(["ticker", "round", "window"], sort=False):
        g = E.priced(g.sort_values("date"))
        for arm, col in (("cnn", "pred"), ("cnn_raw", "pred_raw")):
            tab = C.fold_table(g["date"].values, g["y_price"].values, g[col].values, g["base"].values, folds)
            out.append(tab.assign(ticker=t, round=r, window=w, arm=arm))
    cols = ["ticker", "round", "window", "arm", "fold", "rmse", "naive_rmse", "ratio", "n"]
    return pd.concat(out, ignore_index=True)[cols]


def pick_window(t: pd.DataFrame) -> dict:
    """Lowest pooled ratio of the CNN (with lambda); and the shortest W within 1 SE of it."""
    t = t[t["arm"] == "cnn"]
    order = [label(w) for w in WINDOWS if label(w) in set(t["window"])]
    pooled = t[t["fold"].astype(str) == "all"].set_index("window")["ratio"].reindex(order)
    se = {w: C.one_se(t[(t["window"] == w) & (t["fold"].astype(str) != "all")]["ratio"]) for w in order}
    w_star = pooled.idxmin()
    w_1se = next(w for w in order if pooled[w] <= pooled[w_star] + se[w_star])
    return {"window": w_star, "ratio": float(pooled[w_star]), "se": se[w_star],
            "window_1se": w_1se, "ratio_1se": float(pooled[w_1se]),
            "pooled": {w: float(pooled[w]) for w in order}}


def plot(t: pd.DataFrame, ticker: str, round_name: str, pick: dict, path):
    order = [label(w) for w in WINDOWS if label(w) in set(t["window"])]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, (arm, name) in enumerate((("cnn", "CNN (lambda from holdout)"), ("cnn_raw", "CNN raw (lambda = 1)"))):
        a = t[t["arm"] == arm]
        pooled = a[a["fold"].astype(str) == "all"].set_index("window")["ratio"].reindex(order)
        se = [C.one_se(a[(a["window"] == w) & (a["fold"].astype(str) != "all")]["ratio"]) for w in order]
        ax.errorbar(x + (k - 0.5) * 0.08, pooled.values, yerr=se, marker="o", capsize=3, label=name,
                    linestyle="-" if arm == "cnn" else "--")
    ax.axhline(1.0, color="black", lw=1)
    ax.axvline(order.index(pick["window"]), color="grey", lw=6, alpha=0.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}\n(~{int(w) // 20} mo)" if w != "all" else "all" for w in order])
    ax.set_xlabel("train window W (trading days, last 20% = holdout)")
    ax.set_ylabel("RMSE / naive RMSE (5 folds, bar = 1 SE)")
    ax.set_title(f"CNN {ticker} {round_name}: chosen W = {pick['window']}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--fast", action="store_true", help="1 seed, 5 epochs, first block of fold 1 only")
    ap.add_argument("--tickers", nargs="+", default=list(C.TICKERS))
    ap.add_argument("--rounds", nargs="+", default=list(C.ROUNDS))
    a = ap.parse_args(argv)
    out = OUT / ("fast" if a.fast else "full")
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    days, folds, _ = D.periods()
    for t in a.tickers:  # build the image caches once, before the workers start
        for r in a.rounds:
            D.load(t, r, 30)
    seeds, epochs = ((0,), 5) if a.fast else (E.SEEDS, Config().max_epochs)
    jobs = []
    for t in a.tickers:
        for r in a.rounds:
            for w in WINDOWS:
                for i, f in enumerate(folds, 1):
                    for j, b in enumerate(E.blocks(f, BLOCK)):
                        if a.fast and (i > 1 or j > 0):
                            continue
                        part = parts / f"{t}_{r}_{label(w)}_f{i}b{j}.csv"
                        jobs.append((t, r, w, i, b, seeds, epochs, part))
    # longest windows first so the pool ends evenly
    jobs.sort(key=lambda j: -(10_000 if j[2] is None else j[2]))
    print(f"{len(jobs)} blocks x {len(seeds)} seeds on {a.jobs} processes", flush=True)
    t0, done, res = time.time(), 0, []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(_task, *j) for j in jobs]
        for fu in as_completed(futs):
            res.append(fu.result())
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} blocks, {time.time() - t0:.0f}s", flush=True)
    pred = pd.concat(res, ignore_index=True)
    pred["window"] = pred["window"].astype(str)  # parts read back from csv give 20, fresh ones "20"
    pred = pred.sort_values(["ticker", "round", "window", "date"])
    pred.to_csv(out / "predictions.csv", index=False)
    if a.fast:
        print(pred.groupby(["ticker", "round", "window"])[["secs", "train_images"]].mean())
        return 0
    table = score(pred, folds)
    table.to_csv(out / "scores.csv", index=False)
    chosen = {}
    for (t, r), g in table.groupby(["ticker", "round"]):
        pick = pick_window(g)
        chosen.setdefault(t, {})[r] = pick
        plot(g, t, r, pick, out / f"{t}_{r}.png")
    (out / "chosen.json").write_text(json.dumps(chosen, indent=2))
    print(json.dumps(chosen, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
