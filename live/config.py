"""Every tunable value lives here, so the team edits one file (not the jobs)."""
from datetime import date, datetime
from zoneinfo import ZoneInfo

TZ = "Asia/Bangkok"

# Live window (inclusive) and what we track. Values are Yahoo symbols.
LIVE_START = date(2026, 9, 28)
LIVE_END = date(2026, 10, 26)
TICKERS = {"ADVANC": "ADVANC.BK", "KBANK": "KBANK.BK"}
HISTORY_START = "2021-01-01"   # we re-download the FULL history every run

# SET holidays inside the live window. The 08:30 morning job runs BEFORE the
# market opens, so "no bar today" can't detect a holiday -- use this list.
# Values come from the project spec; double-check against the official SET calendar.
MARKET_HOLIDAYS = {date(2026, 10, 13), date(2026, 10, 23)}

# Training recipe (same as models_core/src/wfv.py)
TRAIN_WINDOW_YEARS = 3
EMBARGO_DAYS = 5
INNER_TRAIN_FRACTION = 0.8

# Task 4 temporary rule
TASK2_HURDLE = 0.5
STOP_LOSS_PCT = 1.5
MAX_TRADES_PER_DAY = 2
MIN_POSITION_CHANGE = 0.25
FEE_RATE = 0.00157

# A daily bar for "today" is only trusted after this Bangkok hour
# (SET closes 16:30; we wait for the closing auction + Yahoo to settle).
DAILY_FINAL_HOUR = 17
INTRADAY_MINUTES = 15


def bangkok_now() -> datetime:
    """Current time as a timezone-aware Bangkok datetime."""
    return datetime.now(ZoneInfo(TZ))


def is_trading_day(d: date) -> bool:
    """Mon-Fri and not a listed holiday."""
    return d.weekday() < 5 and d not in MARKET_HOLIDAYS