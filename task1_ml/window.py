"""How many past days should a model train on? 5-fold walk-forward over the same 184 days
(2026-01-20 .. 2026-10-28) for ADVANC and KBANK, morning and afternoon.

Everything is fixed except the window: all candidate features, default parameters of each
model (core.DEFAULTS, set before running), refit every 5 days. Windows 20, 40, 60, 80, 125
trading days (~1, 2, 3, 4, 6 months) and "all" (every earlier day).

Rule (set before running): for each window take the best pooled ratio (RMSE / naive RMSE)
of the main models (Ridge, RandomForest, HistGB, ANN, Ensemble; StepLogit is only a
reference); W* = the window with the lowest; pick the shortest window whose ratio is within
one standard error (fold-to-fold) of W*'s.

    python -m task1_ml.window [--jobs 4] [--features-from task1_ml/results/walkforward/stable.json --tag selected]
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

from task1_ml import core as C  # noqa: E402

WINDOWS = [20, 40, 60, 80, 125, None]
MAIN = C.PRIMARY + ["Ensemble"]


def label(w) -> str:
    return "all" if w is None else str(w)


def run_one(ticker: str, round_name: str, days: list, features: list | None) -> pd.DataFrame:
    frame = C.load_frame(ticker, round_name)
    feats = C.candidates(round_name) if features is None else features
    folds = C.make_folds(days)
    out = []
    for w in WINDOWS:
        preds = C.walk_forward(frame, feats, days, C.ARMS, w)
        ev = frame[frame["date"].isin(days)]
        for arm, p in preds.items():
            t = C.fold_table(ev["date"].values, ev["y_price"].values, p, ev["close"].values, folds)
            t.insert(0, "window", label(w))
            t.insert(0, "model", arm)
            out.append(t)
        print(f"{ticker} {round_name} window {label(w)} done", flush=True)
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "round", round_name)
    res.insert(0, "ticker", ticker)
    return res


def pick_window(table: pd.DataFrame) -> dict:
    t = table[table["model"].isin(MAIN)]
    pooled = t[t["fold"].astype(str) == "all"]
    order = [label(w) for w in WINDOWS]
    best_by_w = pooled.loc[pooled.groupby("window")["ratio"].idxmin()].set_index("window").reindex(
        [w for w in order if w in set(pooled["window"])])
    w_star = best_by_w["ratio"].idxmin()
    m_star = best_by_w.loc[w_star, "model"]
    folds = t[(t["window"] == w_star) & (t["model"] == m_star) & (t["fold"].astype(str) != "all")]["ratio"]
    se = C.one_se(folds)
    limit = best_by_w.loc[w_star, "ratio"] + se
    chosen = next(w for w in best_by_w.index if best_by_w.loc[w, "ratio"] <= limit)
    return {"window": chosen, "model_at_window": best_by_w.loc[chosen, "model"],
            "ratio_at_window": float(best_by_w.loc[chosen, "ratio"]), "best_window": w_star,
            "best_model": m_star, "best_ratio": float(best_by_w.loc[w_star, "ratio"]), "se": se}


def plot(table: pd.DataFrame, ticker: str, round_name: str, pick: dict, path):
    order = [label(w) for w in WINDOWS]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm in C.ARMS:
        t = table[table["model"] == arm]
        pooled = t[t["fold"].astype(str) == "all"].set_index("window")["ratio"].reindex(order)
        se = [C.one_se(t[(t["window"] == w) & (t["fold"].astype(str) != "all")]["ratio"]) for w in order]
        ax.errorbar(x + (C.ARMS.index(arm) - 2.5) * 0.04, pooled.values, yerr=se, marker="o", capsize=3,
                    label=arm, linestyle="--" if arm == "StepLogit" else "-", alpha=0.85)
    ax.axhline(1.0, color="black", lw=1)
    ax.axvline(order.index(pick["window"]), color="grey", lw=6, alpha=0.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}\n(~{int(w) // 20} mo)" if w != "all" else "all" for w in order])
    ax.set_xlabel("train window (trading days)")
    ax.set_ylabel("RMSE / naive RMSE (5 folds, error bar = 1 SE)")
    ax.set_title(f"{ticker} {round_name}: chosen window {pick['window']}")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=list(C.TICKERS))
    ap.add_argument("--rounds", nargs="+", default=list(C.ROUNDS))
    ap.add_argument("--features-from", default=None)
    ap.add_argument("--tag", default="all_features")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    out = C.RESULTS / "window" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    days = C.eval_days([C.load_frame(t, r) for t in C.TICKERS for r in C.ROUNDS])
    feats = json.loads(open(a.features_from).read()) if a.features_from else {}
    jobs = [(t, r) for t in a.tickers for r in a.rounds]
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {j: ex.submit(run_one, j[0], j[1], days, feats.get(j[0], {}).get(j[1])) for j in jobs}
        tables = {j: f.result() for j, f in futs.items()}
    chosen_path = out / "chosen.json"
    chosen = json.loads(chosen_path.read_text()) if chosen_path.exists() else {}
    for (t, r), table in tables.items():
        table.to_csv(out / f"{t}_{r}.csv", index=False)
        pick = pick_window(table)
        chosen.setdefault(t, {})[r] = pick
        plot(table, t, r, pick, out / f"{t}_{r}.png")
    chosen_path.write_text(json.dumps(chosen, indent=2, default=str))
    print(json.dumps(chosen, indent=2, default=str))


if __name__ == "__main__":
    main()
