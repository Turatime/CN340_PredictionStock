"""CNN choices made inside train only (target days up to config.TRAIN_END).

For each round, every bar interval x number of bars x learning rate is trained on the
first 80% of the train days and scored on the last 20% (the same days stop the training
early); val is never read. Score: RMSE of the whole-step price over the RMSE of naive.
Screening uses one seed; the finalist run (ml/task1_session/finalists.py) uses three.

Writes results/clean/<round>.json with the chosen setting.

    python -m advanc.cnn.task1_session.clean [--fast]
"""
from __future__ import annotations

import argparse
import itertools
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from advanc.cnn.task1_session.intervals import build_samples, close_morning_at_1230, official_base
from advanc.cnn.task1_session.run import train_predict
from advanc.ml.task1_session.config import ROUNDS, TICKER, TRAIN_END
from advanc.ml.task1_session.data.daily import daily_table, load_bars
from advanc.ml.task1_session.data.dataset import load_dividends
from advanc.ml.task1_session.evaluation.extra import tick_size
from advanc.ml.task1_session.ticks import nearest_steps

OUT = Path(__file__).resolve().parent / "results" / "clean"
INTERVALS = ("5m", "15m", "30m", "1h")
N_BARS = (30, 60)
LRS = (1e-3, 3e-4)
EPOCHS = 40
INNER_SHARE = 0.2


def samples(round_name: str, interval: str, n_bars: int):
    day = daily_table(load_bars(TICKER, "1h"))
    s = build_samples(close_morning_at_1230(load_bars(TICKER, interval)), day, load_dividends(), round_name, n_bars)
    last = official_base(s.sort_values("t").groupby("date").tail(1), day, round_name).set_index("date")
    return s, last


def whole_steps(frame: pd.DataFrame, move_bps: np.ndarray) -> np.ndarray:
    base = frame["price_t"].values - frame["xd"].values
    tick = np.array([tick_size(x) for x in base])
    return base + tick * nearest_steps(base * move_bps / 1e4 / tick)


def fit_predict(s: pd.DataFrame, last: pd.DataFrame, cfg: dict, train_until, predict_days, seeds=(0, 1, 2),
                epochs: int = EPOCHS) -> np.ndarray:
    """Train on every sample whose target day is before `train_until` (XD targets left out),
    stop early on the last 20% of those days, predict the whole-step price of
    `predict_days` at their forecast time."""
    days = sorted(d for d in last.index if d < pd.Timestamp(train_until))
    cut = days[int(len(days) * (1 - INNER_SHARE))]
    fit = s[(s["date"] < cut) & (s["xd"] == 0)].reset_index(drop=True)
    stop = last.loc[[d for d in days if d >= cut]].reset_index()
    pred = last.loc[list(predict_days)].reset_index()
    out = []
    for seed in seeds:
        _, p, _ = train_predict(fit, stop, pred, seed, epochs, log=lambda *x: None, lr=cfg["lr"])
        out.append(p)
    return whole_steps(pred, np.mean(out, axis=0))


def run_round(round_name: str, fast: bool = False) -> dict:
    torch.set_num_threads(3)
    rows = []
    for iv, nb, lr in itertools.product(INTERVALS, N_BARS, LRS):
        s, last = samples(round_name, iv, nb)
        train_days = sorted(d for d in last.index if d <= pd.Timestamp(TRAIN_END))
        if len(train_days) < 80:
            continue
        cut = train_days[int(len(train_days) * (1 - INNER_SHARE))]
        inner = [d for d in train_days if d >= cut]
        assert max(inner) <= pd.Timestamp(TRAIN_END)
        # screening: fit on days before the inner block, stop early on and score the inner block
        fit = s[(s["date"] < cut) & (s["xd"] == 0)].reset_index(drop=True)
        hold = last.loc[inner].reset_index()
        _, p, _ = train_predict(fit, hold, hold, 0, 5 if fast else EPOCHS, log=lambda *x: None, lr=lr)
        pred = whole_steps(hold, p)
        base = hold["price_t"].values - hold["xd"].values
        r = float(np.sqrt(np.mean((hold["y_price"] - pred) ** 2)) / np.sqrt(np.mean((hold["y_price"] - base) ** 2)))
        rows.append({"interval": iv, "n_bars": nb, "lr": lr, "inner_ratio": r, "train_days": len(train_days),
                     "inner_days": f"{inner[0].date()}..{inner[-1].date()}"})
        print(round_name, iv, nb, lr, round(r, 4), flush=True)
    best = min(rows, key=lambda x: x["inner_ratio"])
    return {"round": round_name, "train_end": TRAIN_END, "screen": rows, "chosen": best}


def _job(args):
    warnings.filterwarnings("ignore")
    res = run_round(*args)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{res['round']}.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--rounds", nargs="+", default=list(ROUNDS), choices=list(ROUNDS))
    args = ap.parse_args(argv)
    with ProcessPoolExecutor(max_workers=len(args.rounds)) as ex:
        for res in ex.map(_job, [(r, args.fast) for r in args.rounds]):
            print(res["round"], "chosen", res["chosen"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
