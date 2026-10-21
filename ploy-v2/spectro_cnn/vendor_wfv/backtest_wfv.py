"""
Shared P&L simulation helpers for Task 4 (trading signal / position
sizing), applied on top of Task 1's price predictions and Task 2's
direction predictions.

By default this is an IDEALIZED backtest: no commission, spread, or
slippage, and positions are assumed fully executable at each day's close.
Pass cost_per_turnover to also charge a realistic round-trip cost on any
day the position actually changes -- this matters a lot for the
"continuous" signals, which rebalance a little every day (high turnover),
versus the "hurdle" signals, which only trade on entry/exit.
"""

import numpy as np

# Rough Thai retail-equity round-trip cost assumption: ~0.15% brokerage
# commission + SET/clearing fees + a small slippage allowance, charged on
# the size of the position CHANGE (turnover), not on the position itself.
# E.g. going from flat (0) to fully long (1.0) costs 0.15%; flipping from
# fully short (-1.0) to fully long (1.0) costs 0.30% (turnover = 2.0).
DEFAULT_COST_PER_TURNOVER = 0.0015


def compute_pnl_metrics(position: np.ndarray, actual_return: np.ndarray, cost_per_turnover: float = 0.0) -> dict:
    """position: array in [-1, 1] (fraction of capital long/short each day,
    0 = flat / no trade). actual_return: that day's REAL next-day return.
    cost_per_turnover: fraction of capital charged per unit of |position
    change| each day (0.0 = idealized, no-cost backtest -- the previous
    default behavior). Returns summary metrics plus the equity curve
    (starting at 1.0)."""
    position = np.asarray(position, dtype=float)
    actual_return = np.asarray(actual_return, dtype=float)

    prev_position = np.concatenate([[0.0], position[:-1]])
    turnover = np.abs(position - prev_position)
    cost = turnover * cost_per_turnover

    daily_pnl = position * actual_return - cost
    equity_curve = np.cumprod(1 + daily_pnl)

    active = position != 0
    n_trades = int(active.sum())
    win_rate_pct = float((daily_pnl[active] > 0).mean() * 100) if n_trades > 0 else float("nan")

    # Thai stocks move in fixed tick sizes, so ~20-25% of days close
    # UNCHANGED (actual_return == 0). The plain win_rate_pct above counts
    # those flat days as non-wins, which drags every strategy's win rate
    # down to ~40% -- even Buy & Hold. win_rate_ex_flat_pct only counts
    # active days where the price actually moved, and is judged on the
    # GROSS direction call (position * actual_return > 0), so trading
    # costs don't turn a correct call into a "loss".
    flat = active & (actual_return == 0)
    moved = active & (actual_return != 0)
    n_flat = int(flat.sum())
    gross_pnl = position * actual_return
    win_rate_ex_flat_pct = float((gross_pnl[moved] > 0).mean() * 100) if moved.sum() > 0 else float("nan")

    if daily_pnl.std() > 0:
        sharpe = float(daily_pnl.mean() / daily_pnl.std() * np.sqrt(252))
    else:
        sharpe = 0.0

    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max
    max_drawdown_pct = float(drawdown.min() * 100)

    total_return_pct = float((equity_curve[-1] - 1) * 100)
    avg_daily_turnover = float(turnover.mean())

    return {
        "n_trades": n_trades,
        "win_rate_pct": win_rate_pct,
        "win_rate_ex_flat_pct": win_rate_ex_flat_pct,
        "n_flat_days": n_flat,
        "total_return_pct": total_return_pct,
        "sharpe": sharpe,
        "max_drawdown_pct": max_drawdown_pct,
        "avg_daily_turnover": avg_daily_turnover,
        "equity_curve": equity_curve,
    }


def buy_and_hold_metrics(actual_return: np.ndarray, cost_per_turnover: float = 0.0) -> dict:
    return compute_pnl_metrics(np.ones_like(actual_return), actual_return, cost_per_turnover)
