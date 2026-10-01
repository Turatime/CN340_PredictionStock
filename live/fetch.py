"""Fetch Thai stock prices and store them in Supabase.

Adjusted vs raw (important):
  yfinance gives raw OHLC + 'Adj Close' (dividend-adjusted).
  adj_factor = Adj Close / Close, and adjusted O/H/L = raw O/H/L * adj_factor.
  We store BOTH: adjusted OHLC (features, returns) and close_raw (display,
  Task 3 label, fills). Re-downloading the full history each run avoids
  splicing errors when a stock goes ex-dividend.
"""
import logging
import time
from datetime import datetime

import pandas as pd
import yfinance as yf

from live import config, fetch_set
from live.db import DataUnavailable, upsert

log = logging.getLogger(__name__)


def _retry(fn, tries=3, wait=5):
    """Yahoo is flaky: retry a few times, then give up as DataUnavailable."""
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors, rate limits, ...
            last = e
            log.warning("fetch attempt %d/%d failed: %s", i + 1, tries, e)
            time.sleep(wait)
    raise DataUnavailable(f"yfinance failed after {tries} tries: {last}")


# ---------- pure conversion functions (easy to unit-test) ----------

def normalise_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """yfinance daily frame (auto_adjust=False) -> rows for prices_daily."""
    if raw is None or raw.empty:
        raise DataUnavailable("no daily rows returned")
    df = raw.rename(columns=str.lower)
    df = df.dropna(subset=["close", "adj close"])
    df = df[df["close"] > 0]                       # avoid dividing by zero below
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)                # keep the local (Bangkok) calendar date
    f = df["adj close"] / df["close"]              # adjustment factor
    out = pd.DataFrame({
        "date": list(idx.strftime("%Y-%m-%d")),
        "open": (df["open"] * f).to_numpy(),
        "high": (df["high"] * f).to_numpy(),
        "low": (df["low"] * f).to_numpy(),
        "close": df["adj close"].to_numpy(),       # adjusted close
        "adj_close": df["adj close"].to_numpy(),
        "close_raw": df["close"].to_numpy(),
        "volume": df["volume"].fillna(0).astype("int64").to_numpy(),
    })
    return out.drop_duplicates("date", keep="last").reset_index(drop=True)


def drop_incomplete_today(df: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Remove today's daily row unless the market has finished.
    Why: during the day Yahoo returns a half-finished bar; using it would
    leak a wrong 'close' into features."""
    if now.hour >= config.DAILY_FINAL_HOUR:
        return df
    return df[df["date"] < now.strftime("%Y-%m-%d")].reset_index(drop=True)


def normalise_intraday(raw: pd.DataFrame) -> pd.DataFrame:
    """yfinance 15m frame -> rows for prices_intraday (ts in UTC)."""
    if raw is None or raw.empty:
        raise DataUnavailable("no intraday rows returned")
    df = raw.rename(columns=str.lower).dropna(subset=["close"])
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize(config.TZ) if idx.tz is None else idx
    out = df[["open", "high", "low", "close", "volume"]].copy()
    out["volume"] = out["volume"].fillna(0).astype("int64")
    out.insert(0, "ts", idx.tz_convert("UTC"))     # bar START time
    return out.drop_duplicates("ts", keep="last").reset_index(drop=True)


def complete_bars(df: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Keep only finished bars (start + 15 min <= now); the last one is still forming."""
    end = df["ts"] + pd.Timedelta(minutes=config.INTRADAY_MINUTES)
    return df[end <= pd.Timestamp(now)].reset_index(drop=True)


# ---------- sources: yfinance first, SET as fallback ----------

def _yf_daily(ticker):
    sym = config.TICKERS[ticker]
    return normalise_daily(_retry(lambda: yf.Ticker(sym).history(
        start=config.HISTORY_START, auto_adjust=False, actions=False)))


def _yf_intraday(ticker):
    sym = config.TICKERS[ticker]
    return normalise_intraday(_retry(lambda: yf.Ticker(sym).history(
        period="5d", interval="15m", auto_adjust=False, actions=False)))


def _first_working(sources, ticker):
    """Try each source in order; return (source_name, dataframe)."""
    errors = []
    for name, fn in sources:
        try:
            return name, fn(ticker)
        except Exception as e:
            errors.append(f"{name}: {e}")
    raise DataUnavailable("; ".join(errors))


# ---------- public API used by the jobs ----------

def refresh_daily(client, ticker, now=None):
    """Download full history, drop unfinished 'today', upsert. Returns (df, source)."""
    now = now or config.bangkok_now()
    source, df = _first_working([("yfinance", _yf_daily), ("set", fetch_set.daily)], ticker)
    df = drop_incomplete_today(df, now)
    rows = df.to_dict("records")
    fetched = now.isoformat()
    for r in rows:
        r.update(ticker=ticker, source=source, fetched_at=fetched)
    upsert(client, "prices_daily", rows, "ticker,date")
    return df, source


def refresh_intraday(client, ticker, now=None):
    """Fetch recent 15m bars, keep finished ones, upsert. Returns (df, source)."""
    now = now or config.bangkok_now()
    source, df = _first_working([("yfinance", _yf_intraday), ("set", fetch_set.intraday)], ticker)
    df = complete_bars(df, now)
    rows = df.to_dict("records")
    for r in rows:
        r.update(ticker=ticker, source=source)
    upsert(client, "prices_intraday", rows, "ticker,ts")
    return df, source