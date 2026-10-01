"""SET.or.th fallback price source (best effort, isolated in this one module).

NOT IMPLEMENTED: I could not verify a stable SET endpoint. Until someone fills
these in, fetch.py logs the failure and exits cleanly if yfinance is down."""
from live.db import DataUnavailable


def daily(ticker):
    raise DataUnavailable("SET fallback not implemented")


def intraday(ticker):
    raise DataUnavailable("SET fallback not implemented")