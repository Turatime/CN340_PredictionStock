"""
Turn the engineered-feature series into modeling-ready train/val/test sets
that correctly represent "predict tomorrow's outcome using only data known
before tomorrow's market open."

Two important corrections handled here (do NOT skip these -- see the two
checks printed at the end of main()):

1. NEXT-DAY TARGET SHIFT.
   In the raw data, Target_Close_Price / Target_Up_Down / Target_Even_Odd
   on row t describe day t's OWN outcome (Target_Close_Price == Close on
   the same row, Target_Up_Down == direction vs the previous close, etc.),
   not tomorrow's. Predicting "tomorrow, before the market opens" means:
   features from day t (known once day t's market has closed) -> label
   from day t+1. So every target column is shifted by -1 row (row t's
   model-ready target = the raw target originally stored on row t+1)
   before anything is split. The final calendar row has no "tomorrow" and
   is dropped.

2. EMBARGO GAP AT SPLIT BOUNDARIES.
   Because the label now comes from the *next* row, the last row of train
   (dated TRAIN_END) carries a label that actually belongs to val's first
   day, and likewise across the val/test boundary. Rather than leak that
   row into either side, it is dropped entirely -- this is the "gap"
   between splits. Everything else about the row (its own features) is
   unaffected; only that one boundary row per split edge is embargoed.

Usage:
    python src/prepare_dataset.py
Reads data/raw/{TICKER}_full_2021_2026.csv, writes
data/processed/{TICKER}_{train,val,test}_model.csv -- the file every
task's training script should read from.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from features import build_features

TARGET_COLS = [config.TARGET_CLOSE_PRICE, config.TARGET_UP_DOWN, config.TARGET_EVEN_ODD]


def shift_targets_to_next_day(df: pd.DataFrame) -> pd.DataFrame:
    """Replace each same-day Target_* column with tomorrow's real value,
    then drop the final row (it has no tomorrow to predict)."""
    df = df.sort_values("Date").reset_index(drop=True).copy()
    for col in TARGET_COLS:
        df[col] = df[col].shift(-1)
    df = df.iloc[:-1].reset_index(drop=True)  # last row: no next day exists
    return df


def split_with_gap(df: pd.DataFrame):
    """Date-based train/val/test split with a 1-row embargo gap at each
    boundary, so no row's (now next-day) target crosses into the other
    split. `next_date` is the calendar date the target actually came from
    (the row immediately after, before shifting)."""
    df = df.sort_values("Date").reset_index(drop=True)
    next_date = df["Date"].shift(-1)  # date the (already-shifted) target belongs to

    start = pd.Timestamp(config.START_DATE)
    train_end = pd.Timestamp(config.TRAIN_END)
    val_end = pd.Timestamp(config.VAL_END)

    df = df[df["Date"] >= start]
    next_date = next_date.loc[df.index]

    in_train = (df["Date"] <= train_end) & (next_date <= train_end)
    in_val = (df["Date"] > train_end) & (df["Date"] <= val_end) & (next_date <= val_end)
    in_test = df["Date"] > val_end

    train = df[in_train].reset_index(drop=True)
    val = df[in_val].reset_index(drop=True)
    test = df[in_test].reset_index(drop=True)
    return train, val, test


def main():
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for ticker in config.TICKERS:
        raw_path = config.RAW_DATA_DIR / config.RAW_FILENAME_TEMPLATE.format(ticker=ticker)
        raw = pd.read_csv(raw_path, parse_dates=["Date"])

        full = build_features(raw)
        full = shift_targets_to_next_day(full)
        train, val, test = split_with_gap(full)

        for split_name, split_df in (("train", train), ("val", val), ("test", test)):
            out_path = config.PROCESSED_DATA_DIR / f"{ticker}_{split_name}_model.csv"
            split_df.to_csv(out_path, index=False)

        # --- sanity checks -------------------------------------------------
        gap_train_val = (val["Date"].min() - train["Date"].max()).days
        gap_val_test = (test["Date"].min() - val["Date"].max()).days
        print(
            f"{ticker}: train={len(train)} ({train['Date'].min().date()}..{train['Date'].max().date()}), "
            f"val={len(val)} ({val['Date'].min().date()}..{val['Date'].max().date()}), "
            f"test={len(test)} ({test['Date'].min().date()}..{test['Date'].max().date()}) "
            f"| calendar gap train->val={gap_train_val}d, val->test={gap_val_test}d"
        )
        # confirm the target shift actually happened (spot check row 0)
        first_row_date = train["Date"].iloc[0]
        raw_row_next = raw[raw["Date"] > first_row_date].iloc[0]
        assert abs(train[config.TARGET_CLOSE_PRICE].iloc[0] - raw_row_next["Close"]) < 1e-6, (
            "target shift check failed -- target does not match next day's close"
        )

    print("OK: targets confirmed shifted to next-day; boundary rows embargoed.")


if __name__ == "__main__":
    main()
