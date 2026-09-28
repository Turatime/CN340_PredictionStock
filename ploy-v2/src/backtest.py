"""
Shared P&L simulation helpers for Task 4 (trading signal / position
sizing), applied on top of Task 1's price predictions and Task 2's
direction predictions.

This is an IDEALIZED backtest: no commission, spread, or slippage, and
positions are assumed fully executable at each day's close. It exists to
compare signal quality across models/hurdles, not to claim realistic
expected trading returns.
"""

import numpy as np


def compute_pnl_metrics(position: np.ndarray, actual_return: np.ndarray) -> dict:
    """position: array in [-1, 1] (fraction of capital long/short each day,
    0 = flat / no trade). actual_return: that day's REAL next-day return.
    Returns summary metrics plus the equity curve (starting at 1.0)."""
    position = np.asarray(position, dtype=float)
    actual_return = np.asarray(actual_return, dtype=float)

    daily_pnl = position * actual_return
    equity_curve = np.cumprod(1 + daily_pnl)

    active = position != 0
    n_trades = int(active.sum())
    win_rate_pct = float((daily_pnl[active] > 0).mean() * 100) if n_trades > 0 else float("nan")

    if daily_pnl.std() > 0:
        sharpe = float(daily_pnl.mean() / daily_pnl.std() * np.sqrt(252))
    else:
        sharpe = 0.0

    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max
    max_drawdown_pct = float(drawdown.min() * 100)

    total_return_pct = float((equity_curve[-1] - 1) * 100)

    return {
        "n_trades": n_trades,
        "win_rate_pct": win_rate_pct,
        "total_return_pct": total_return_pct,
        "sharpe": sharpe,
        "max_drawdown_pct": max_drawdown_pct,
        "equity_curve": equity_curve,
    }


def buy_and_hold_metrics(actual_return: np.ndarray) -> dict:
    return compute_pnl_metrics(np.ones_like(actual_return), actual_return)
