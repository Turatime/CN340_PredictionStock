"""Score the CNN on the same 184 development days as the ML model (refit every 5 days).

Slow: about 2 hours per stock. Writes results/cnn_predictions.csv.

    python -m task1_price_<stock>.cnn.evaluate [--jobs 7] [--rounds morning] [--folds 1 2]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from ..config import CNN_FOLD_SETTINGS, CNN_WINDOW, REFIT_DAYS, RESULTS_DIR, ROUNDS
from ..ml.engine import price
from ..ml.evaluate import load_folds, score
from . import images as I
from . import network as N


def run_block(round_name: str, fold: int, block: list) -> pd.DataFrame:
    torch.set_num_threads(1)
    cfg = N.Config(**(CNN_FOLD_SETTINGS[round_name] + [{}])[fold - 1])
    meta, images = I.build(round_name, cfg.n_bars)
    nets = N.fit(meta, images, block[0], CNN_WINDOW[round_name], cfg)
    te = (meta["date"].isin(block) & meta["forecast"]).values
    mv = N.predict(nets, images[te])
    g = meta[te]
    return pd.DataFrame({"date": g["date"].values, "round": round_name, "close": g["base"].values,
                         "y_price": g["y_price"].values, "fold": fold, "model": "CNN", "lam": 1.0, "move_bps": mv,
                         "pred": price(g["base"].values, mv, 1.0)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--rounds", nargs="+", default=list(ROUNDS))
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    a = ap.parse_args()
    folds = load_folds()
    jobs = [(r, k, folds[k][i:i + REFIT_DAYS]) for r in a.rounds for k in a.folds
            for i in range(0, len(folds[k]), REFIT_DAYS)]
    with ProcessPoolExecutor(a.jobs) as ex:
        pred = pd.concat(ex.map(run_block, *zip(*jobs))).sort_values(["round", "date"])
    if a.rounds == list(ROUNDS) and len(a.folds) == 6:
        pred.to_csv(RESULTS_DIR / "cnn_predictions.csv", index=False)
    print(score(pred).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
