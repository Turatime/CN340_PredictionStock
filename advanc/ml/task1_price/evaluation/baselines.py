"""Baselines every model has to beat.

naive  price(t+15) = price(t). The random-walk forecast. Meese and Rogoff (1983)
       showed it is hard to beat for asset prices, and Hyndman and
       Athanasopoulos, Forecasting: Principles and Practice (3rd ed.), section
       5.2 lists it as the benchmark for random-walk-like series.
drift  price(t+15) = price(t) * (1 + mean 15-minute return of the train rows).
       The "drift method" in the same FPP3 section, estimated on train only.
"""
from __future__ import annotations

import numpy as np

BASELINES = ["naive", "drift"]


def baseline_ret_bps(name: str, n_rows: int, train_ret_bps) -> np.ndarray:
    if name == "naive":
        return np.zeros(n_rows)
    if name == "drift":
        return np.full(n_rows, float(np.mean(train_ret_bps)))
    raise ValueError(name)
