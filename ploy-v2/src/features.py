"""
Feature engineering for the CN340 stock prediction project.

All features are computed strictly from information available *as of* the
close of each trading day (no look-ahead / leakage): a feature on row `t`
never uses data from `t+1` onward. The three target columns
(Target_Close_Price, Target_Up_Down, Target_Even_Odd) describe day t's OWN
outcome in the raw data (Target_Close_Price == that row's own Close, etc.)
-- they are left untouched by this module; shifting them into real
next-day labels is handled separately in src/prepare_dataset.py.

This module only computes indicators -- it does not split or shift targets.
build_features() must be called on the FULL, unsplit raw series (not on an
already-split train/val/test slice): indicators like EMA/MACD/RSI depend on
all prior history, so computing them separately per split would corrupt val
and test with a cold-start warm-up instead of using the real preceding
history. See src/prepare_dataset.py, which calls build_features() and then
handles the next-day target shift + gapped train/val/test split -- that is
the script that produces the files the training scripts should actually
read.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

PRICE_COL = "Close"  # shared raw data is already dividend-adjusted (Close == Adj Close)


# ---------------------------------------------------------------------------
# Individual indicator calculations
# ---------------------------------------------------------------------------

def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Daily % return, plus 1/2/3/5-day lagged returns as separate features."""
    ret = df[PRICE_COL].pct_change()
    df["return_1d"] = ret
    df["return_lag_1"] = ret.shift(1)
    df["return_lag_2"] = ret.shift(2)
    df["return_lag_3"] = ret.shift(3)
    df["return_lag_5"] = ret.shift(5)
    return df


def calculate_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Simple moving averages and price-relative-to-MA ratios."""
    for window in (5, 10, 20):
        sma = df[PRICE_COL].rolling(window).mean()
        df[f"sma_{window}"] = sma
        df[f"price_to_sma_{window}"] = df[PRICE_COL] / sma - 1
    return df


def calculate_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling std dev of daily returns (5-day, 10-day windows)."""
    ret = df[PRICE_COL].pct_change()
    df["volatility_5d"] = ret.rolling(5).std()
    df["volatility_10d"] = ret.rolling(10).std()
    return df


def calculate_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Volume relative to its own recent average (spikes tend to precede moves)."""
    vol_sma_5 = df["Volume"].rolling(5).mean()
    df["volume_ratio_5d"] = df["Volume"] / vol_sma_5
    return df


def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Relative Strength Index (Wilder's smoothing), 0-100 scale."""
    delta = df[PRICE_COL].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    df[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    return df


def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line, and histogram (fast/slow/signal EMA)."""
    ema_fast = df[PRICE_COL].ewm(span=fast, adjust=False).mean()
    ema_slow = df[PRICE_COL].ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()

    df["macd"] = macd
    df["macd_signal"] = macd_signal
    df["macd_hist"] = macd - macd_signal
    return df


def calculate_bollinger_pct_b(df: pd.DataFrame, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger %B: where price sits within its bands (0 = lower band, 1 = upper band)."""
    sma = df[PRICE_COL].rolling(period).mean()
    std = df[PRICE_COL].rolling(period).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    df[f"bb_pct_{period}"] = (df[PRICE_COL] - lower) / (upper - lower)
    return df


def calculate_atr_pct(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average True Range, normalized by price (%) so it's comparable across price levels."""
    prev_close = df[PRICE_COL].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    df[f"atr_pct_{period}"] = atr / df[PRICE_COL]
    return df


def calculate_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Day-of-week only (cheap, sometimes-useful seasonality signal)."""
    df["day_of_week"] = df["Date"].dt.dayofweek
    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

FEATURE_STEPS = [
    calculate_returns,
    calculate_moving_averages,
    calculate_volatility,
    calculate_volume_features,
    calculate_rsi,
    calculate_macd,
    calculate_bollinger_pct_b,
    calculate_atr_pct,
    calculate_calendar_features,
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("Date").reset_index(drop=True).copy()
    for step in FEATURE_STEPS:
        df = step(df)
    return df


def main():
    """Preview only -- builds features on the full series for each ticker
    and prints a summary. Does not write any files; run
    src/prepare_dataset.py to produce the actual modeling-ready CSVs."""
    for ticker in config.TICKERS:
        raw_path = config.RAW_DATA_DIR / config.RAW_FILENAME_TEMPLATE.format(ticker=ticker)
        raw = pd.read_csv(raw_path, parse_dates=["Date"])
        full = build_features(raw)
        n_nan_rows = full.isna().any(axis=1).sum()
        print(
            f"{ticker}: {len(full)} rows, {len(full.columns)} columns "
            f"({n_nan_rows} rows have at least one NaN from rolling-window warm-up)"
        )


if __name__ == "__main__":
    main()
