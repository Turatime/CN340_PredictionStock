"""
Shared P&L simulation helpers for Task 4 (trading signal / position
sizing), applied on top of Task 1's price predictions and Task 2's
direction predictions.

Convention: position[t] is decided at day t's close and held until day
t+1's close, earning actual_return[t] = close[t+1] / close[t] - 1.
Positions live in [-1, +1] (fraction of capital long/short, 0 = flat).

Two levels of realism:
  * compute_pnl_metrics(position, actual_return)
      The original IDEALIZED backtest (no commission / spread / slippage).
      Kept unchanged because live_task4.py imports it.
  * simulate(position, actual_return, close, long_only=True)
      The realistic version used for the report: pays commission + VAT +
      half a SET tick of spread on every change of position (entry, resize,
      exit, and a final exit at the end of the period), optionally clips
      shorts to flat (SET cash accounts cannot short), and counts real
      round-trip trades instead of days in the market.
"""

import numpy as np

# One-way cost per unit of position change, as a fraction of traded value.
# Commission 0.157% + 7% VAT on the commission (= 0.168%), plus half a tick
# of bid/ask spread. Same numbers as paper_trading / live_task4.py.
COMMISSION_RATE = 0.157 / 100 * 1.07


def set_tick(price):
    """SET tick-size table (vectorized), same as <repo>/set_market_rules.py."""
    price = np.asarray(price, dtype=float)
    return np.select(
        [price < 2, price < 5, price < 10, price < 25, price < 100, price < 200, price < 400],
        [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00],
        default=2.00,
    )


def cost_rate(close):
    """One-way cost as a fraction of the traded value at `close`."""
    close = np.asarray(close, dtype=float)
    return COMMISSION_RATE + set_tick(close) / 2 / close


# ---------------------------------------------------------------------------
# Original idealized backtest (unchanged API -- used by live_task4.py)
# ---------------------------------------------------------------------------
def compute_pnl_metrics(position: np.ndarray, actual_return: np.ndarray) -> dict:
    """position: array in [-1, 1] (fraction of capital long/short each day,
    0 = flat / no trade). actual_return: that day's REAL next-day return.
    Returns summary metrics plus the equity curve (starting at 1.0).
    NOTE: n_trades here = number of days with a non-zero position."""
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


# ---------------------------------------------------------------------------
# Realistic backtest (costs, long-only option, real round trips)
# ---------------------------------------------------------------------------
def _sharpe(daily: np.ndarray) -> float:
    return float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0


def _max_drawdown_pct(equity: np.ndarray) -> float:
    running_max = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return float(((equity - running_max) / running_max).min() * 100)


def _round_trips(position: np.ndarray, gross: np.ndarray, rate: np.ndarray, exit_rate: float) -> list[float]:
    """Splits the position path into round-trip trades. A trade opens when the
    position leaves 0 (or flips sign) and closes when it returns to 0 or flips.
    Resizing in the same direction stays inside the same trade. Returns each
    trade's net P&L (sum of its daily gross P&L minus the costs it caused,
    including the exit), as a fraction of capital."""
    trades, current, prev = [], None, 0.0
    for t, pos in enumerate(position):
        prev_sign, sign = np.sign(prev), np.sign(pos)
        if current is not None and sign != prev_sign:          # close (to flat or flip)
            current -= abs(prev) * rate[t]
            trades.append(current)
            current = None
            prev = 0.0
        if sign != 0:
            if current is None:                                  # open
                current = 0.0
            current -= abs(pos - prev) * rate[t]                 # entry / resize cost
            current += gross[t]
        prev = pos
    if current is not None:                                      # still open at the end -> exit
        current -= abs(prev) * exit_rate
        trades.append(current)
    return trades


def simulate(position, actual_return, close, long_only: bool = True) -> dict:
    """Daily close-to-close backtest with trading costs.

    position      : target position per day in [-1, 1]
    actual_return : realised next-day return for each day
    close         : today's close (used for the SET tick -> spread cost)
    long_only     : clip negative positions to 0 (default, SET cash account)

    Returns gross and net metrics, total cost paid, days in the market and
    real round-trip trade stats. The position is closed at the end of the
    period (that exit cost is included in the net numbers)."""
    position = np.asarray(position, dtype=float)
    if long_only:
        position = np.clip(position, 0.0, 1.0)
    actual_return = np.asarray(actual_return, dtype=float)
    close = np.asarray(close, dtype=float)
    rate = cost_rate(close)

    gross = position * actual_return
    changes = np.abs(np.diff(np.r_[0.0, position]))
    costs = changes * rate
    # final exit at the end of the period, priced at the last known close
    # (grown by the last realised return), charged on the last day
    exit_rate = float(cost_rate(close[-1] * (1 + actual_return[-1])))
    costs[-1] += abs(position[-1]) * exit_rate
    net = gross - costs

    eq_gross, eq_net = np.cumprod(1 + gross), np.cumprod(1 + net)
    trades = _round_trips(position, gross, rate, exit_rate)

    return {
        "active_days": int((position != 0).sum()),
        "position_changes": int((changes > 0).sum()),
        "round_trips": len(trades),
        "win_rate_pct": float(np.mean(np.array(trades) > 0) * 100) if trades else float("nan"),
        "gross_return_pct": float((eq_gross[-1] - 1) * 100),
        "net_return_pct": float((eq_net[-1] - 1) * 100),
        "total_cost_pct": float(costs.sum() * 100),
        "sharpe_gross": _sharpe(gross),
        "sharpe_net": _sharpe(net),
        "max_drawdown_net_pct": _max_drawdown_pct(eq_net),
        "equity_gross": eq_gross,
        "equity_net": eq_net,
    }
