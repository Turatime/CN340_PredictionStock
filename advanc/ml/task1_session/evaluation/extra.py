"""Things the 15-minute Task 1 did not have: SET tick rounding, exact-hit rate and the
Diebold-Mariano test (is the model's error really lower than naive's, or luck?)."""
from __future__ import annotations

import numpy as np
from scipy import stats

# SET price steps (SET trading rules, Section on price spread): (upper bound, tick)
SET_TICKS = [(2, 0.01), (5, 0.02), (10, 0.05), (25, 0.10), (100, 0.25), (200, 0.50), (400, 1.0), (np.inf, 2.0)]


def tick_size(price: float) -> float:
    for upper, tick in SET_TICKS:
        if price < upper:
            return tick
    return SET_TICKS[-1][1]


def round_to_tick(prices) -> np.ndarray:
    p = np.asarray(prices, dtype=float)
    ticks = np.array([tick_size(x) for x in p])
    return np.round(p / ticks) * ticks


def exact_hit_rate(y_true, y_pred) -> float:
    """Share of rows where the forecast rounded to the tick grid equals the real price."""
    return float(np.mean(np.isclose(round_to_tick(y_pred), np.asarray(y_true, dtype=float))))


def diebold_mariano(y_true, pred_a, pred_b) -> dict:
    """DM test on squared errors, one-step forecasts, with the Harvey, Leybourne, Newbold
    (1997) small-sample correction. d = e_a^2 - e_b^2; mean d < 0 means A is better.
    One-sided p-value for H1: A has lower squared error than B.
    Diebold, Mariano (1995) J. Business & Economic Statistics 13(3)."""
    y = np.asarray(y_true, dtype=float)
    d = (y - np.asarray(pred_a)) ** 2 - (y - np.asarray(pred_b)) ** 2
    n = len(d)
    var = np.var(d, ddof=0)
    if var == 0:
        return {"dm_stat": 0.0, "p_value": 0.5, "n": n}
    dm = d.mean() / np.sqrt(var / n)
    dm *= np.sqrt((n - 1) / n)  # HLN correction for h = 1
    return {"dm_stat": float(dm), "p_value": float(stats.t.cdf(dm, df=n - 1)), "n": n}
