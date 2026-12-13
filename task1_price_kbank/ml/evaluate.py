"""Score the ML model on the 184 development days (folds 1-5 in time order, results/folds.csv).
Fold 6 = the 10 days after them (29 Oct - 11 Nov 2026), never used to choose anything.

At the start of a fold everything is chosen again from earlier days only; inside the fold the
model is refitted every 5 days. Writes results/ml_predictions.csv.

    python -m task1_price_<stock>.ml.evaluate [--jobs 5]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from ..config import ML_MODEL, REFIT_DAYS, RESULTS_DIR, ROUNDS, TICKER
from . import engine as E


def load_folds() -> dict:
    f = pd.read_csv(RESULTS_DIR / "folds.csv", parse_dates=["date"])
    return {int(k): list(g["date"]) for k, g in f.groupby("fold")}


def run_fold(fold: int, days: list) -> pd.DataFrame:
    frames = E.load_frames()
    d = E.design(frames, days[0])
    st = E.stack(frames, d["columns"])
    out = []
    for i in range(0, len(days), REFIT_DAYS):
        block = days[i:i + REFIT_DAYS]
        for name, p in d["params"].items():
            te = st[st["date"].isin(block) & st["round"].isin([r for r in ROUNDS if ML_MODEL[r] == name])]
            mv = E.fit(st, d["columns"], name, p, block[0]).predict(te[d["columns"]].values)
            out.append(te[["date", "round", "close", "y_price"]].assign(
                fold=fold, model=name, lam=p["lam"], move_bps=mv, pred=E.price(te["close"], mv, p["lam"])))
    return pd.concat(out)


def score(pred: pd.DataFrame) -> pd.DataFrame:
    """ratio = RMSE / RMSE of sending the base price (folds 1-5); moved = share of days the price differs
    from the base; later = the ratio on fold 6."""
    rows = []
    for r, g in pred.groupby("round"):
        g, later = g[g["fold"] <= 5], g[g["fold"] == 6]
        ratio = lambda x: E.rmse(x["y_price"], x["pred"]) / E.rmse(x["y_price"], x["close"])  # noqa: E731
        rows.append({"ticker": TICKER, "round": r, "model": g["model"].iloc[0], "ratio": ratio(g),
                     "rmse": E.rmse(g["y_price"], g["pred"]), "naive_rmse": E.rmse(g["y_price"], g["close"]),
                     "moved": float((g["pred"] != g["close"]).mean()), "n": len(g),
                     **{f"fold{k}": ratio(x) for k, x in g.groupby("fold")},
                     "later": ratio(later) if len(later) else float("nan"), "later_n": len(later)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        pred = pd.concat(ex.map(run_fold, *zip(*load_folds().items())))
    pred = pred.sort_values(["round", "date"])
    pred.to_csv(RESULTS_DIR / "ml_predictions.csv", index=False)
    print(score(pred).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
