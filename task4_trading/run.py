from pathlib import Path

import numpy as np
import pandas as pd

from strategies import (
    buy_and_hold,
    task1_continuous,
    task1_hurdle,
    task2_continuous,
    task2_hurdle,
)
from backtest import run_backtest
from metrics import calculate_metrics

# CONFIG
ROOT_DIR = Path(__file__).resolve().parent.parent

TASK1_DIR = ROOT_DIR / "task1_next_day_price" / "backtest"
TASK2_DIR = ROOT_DIR / "task2_next_day_direction" / "backtest"

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["ADVANC", "KBANK"]

INITIAL_CAPITAL = 100_000.0

# ตาม ploy-v2
HURDLE_FRACTIONS = [0.0, 0.25, 0.50, 0.75]
MIN_TRADES = 20

# ใช้ Fold 1-2 สำหรับเลือก strategy
VALIDATION_FOLDS = [1, 2]

# Fold 3 เป็น final test
FINAL_TEST_FOLD = 3

# LOAD TASK 1 + TASK 2 OOS
def load_task4_data(ticker: str) -> pd.DataFrame:

    task1_path = (
        TASK1_DIR
        / f"oos_predictions_{ticker}.csv"
    )

    task2_path = (
        TASK2_DIR
        / f"oos_predictions_{ticker}.csv"
    )

    if not task1_path.exists():
        raise FileNotFoundError(
            f"Task 1 OOS file not found: {task1_path}"
        )

    if not task2_path.exists():
        raise FileNotFoundError(
            f"Task 2 OOS file not found: {task2_path}"
        )

    # Task 1
    t1 = pd.read_csv(task1_path)

    t1 = t1[
        [
            "Date",
            "Close_Current",
            "Y_Close_Next",
            "Actual_Return_%",
            "Pred_Return_%",
            "Fold",
        ]
    ].copy()

    t1 = t1.rename(
        columns={
            "Fold": "T1_Fold",
        }
    )

    # Task 2
    t2 = pd.read_csv(task2_path)

    t2 = t2[
        [
            "Date",
            "Pred_Direction",
            "Prob_Up",
            "Fold",
        ]
    ].copy()

    t2 = t2.rename(
        columns={
            "Fold": "T2_Fold",
        }
    )
    
    # Date
    t1["Date"] = pd.to_datetime(t1["Date"])
    t2["Date"] = pd.to_datetime(t2["Date"])
    
    # Merge
    df = pd.merge(
        t1,
        t2,
        on="Date",
        how="inner",
        validate="one_to_one",
    )

    df = (
        df
        .sort_values("Date")
        .reset_index(drop=True)
    )

    df.insert(0, "Ticker", ticker)

    # Fold safety check
    mismatch = (
        df["T1_Fold"]
        != df["T2_Fold"]
    )

    if mismatch.any():
        raise ValueError(
            f"{ticker}: Task 1 / Task 2 "
            f"Fold mismatch ({mismatch.sum()} rows)"
        )

    return df

# BACKTEST ONE POSITION
def evaluate_position(
    df: pd.DataFrame,
    position: pd.Series,
) -> tuple[pd.DataFrame, dict]:

    temp = df.copy()

    temp["Position_Strategy"] = position

    bt = run_backtest(
        temp,
        position_column="Position_Strategy",
        initial_capital=INITIAL_CAPITAL,
    )

    metrics = calculate_metrics(
        bt,
        initial_capital=INITIAL_CAPITAL,
    )

    return bt, metrics

# VALIDATION
def run_validation(
    df: pd.DataFrame,
    ticker: str,
):

    validation_df = (
        df[
            df["T1_Fold"].isin(VALIDATION_FOLDS)
        ]
        .copy()
        .reset_index(drop=True)
    )

    # Task 1 sizing cap
    # Pred_Return_% ใน CSV เป็น percentage points
    # เช่น 0.10 = 0.10%
    # percentile ใช้หน่วยเดียวกันได้
    cap1 = float(
        np.percentile(
            np.abs(
                validation_df[
                    "Pred_Return_%"
                ].astype(float)
            ),
            90,
        )
    )

    candidates = []

    # Benchmark: Buy & Hold
    # ไม่เอาไปแข่งเลือก winner
    _, bh_metrics = evaluate_position(
        validation_df,
        buy_and_hold(validation_df),
    )

    # 1. TASK 1 CONTINUOUS
    _, metrics = evaluate_position(
        validation_df,
        task1_continuous(
            validation_df,
            cap=cap1,
        ),
    )

    candidates.append(
        {
            "Ticker": ticker,
            "Strategy": "Task1 Continuous",
            "Kind": "t1_continuous",
            "Cap": cap1,
            "Hurdle_Fraction": np.nan,
            "Hurdle": np.nan,
            **metrics,
        }
    )

    # 2. TASK 1 HURDLE SWEEP
    for frac in HURDLE_FRACTIONS:

        hurdle = frac * cap1

        _, metrics = evaluate_position(
            validation_df,
            task1_hurdle(
                validation_df,
                hurdle=hurdle,
            ),
        )

        # ploy-v2:
        # candidate hurdle ต้องมีอย่างน้อย 20 active trades
        if (
            metrics["Days_In_Market"]
            < MIN_TRADES
        ):
            continue

        candidates.append(
            {
                "Ticker": ticker,
                "Strategy": (
                    f"Task1 Hurdle "
                    f"({frac:.2f}xcap)"
                ),
                "Kind": "t1_hurdle",
                "Cap": cap1,
                "Hurdle_Fraction": frac,
                "Hurdle": hurdle,
                **metrics,
            }
        )

    # 3. TASK 2 CONTINUOUS
    _, metrics = evaluate_position(
        validation_df,
        task2_continuous(
            validation_df
        ),
    )

    candidates.append(
        {
            "Ticker": ticker,
            "Strategy": "Task2 Continuous",
            "Kind": "t2_continuous",
            "Cap": np.nan,
            "Hurdle_Fraction": np.nan,
            "Hurdle": np.nan,
            **metrics,
        }
    )

    # 4. TASK 2 HURDLE SWEEP
    # signal = (Prob_Up - 0.5) * 2
    # cap = 1.0 ตาม ploy-v2
    for frac in HURDLE_FRACTIONS:

        hurdle = frac

        _, metrics = evaluate_position(
            validation_df,
            task2_hurdle(
                validation_df,
                hurdle=hurdle,
            ),
        )

        if (
            metrics["Days_In_Market"]
            < MIN_TRADES
        ):
            continue

        candidates.append(
            {
                "Ticker": ticker,
                "Strategy": (
                    f"Task2 Hurdle "
                    f"({frac:.2f}xcap)"
                ),
                "Kind": "t2_hurdle",
                "Cap": 1.0,
                "Hurdle_Fraction": frac,
                "Hurdle": hurdle,
                **metrics,
            }
        )

    validation_results = pd.DataFrame(
        candidates
    )

    if validation_results.empty:
        raise RuntimeError(
            f"{ticker}: no valid Task 4 candidates"
        )

    # Winner = highest Validation Sharpe
    winner_index = (
        validation_results[
            "Sharpe_Ratio"
        ].idxmax()
    )

    winner = (
        validation_results
        .loc[winner_index]
        .to_dict()
    )

    return (
        validation_results,
        winner,
        bh_metrics,
    )

# CREATE POSITION FROM LOCKED WINNER
def position_from_winner(
    df: pd.DataFrame,
    winner: dict,
) -> pd.Series:

    kind = winner["Kind"]

    if kind == "t1_continuous":

        return task1_continuous(
            df,
            cap=float(
                winner["Cap"]
            ),
        )

    if kind == "t1_hurdle":

        return task1_hurdle(
            df,
            hurdle=float(
                winner["Hurdle"]
            ),
        )

    if kind == "t2_continuous":

        return task2_continuous(
            df
        )

    if kind == "t2_hurdle":

        return task2_hurdle(
            df,
            hurdle=float(
                winner["Hurdle"]
            ),
        )

    raise ValueError(
        f"Unknown strategy kind: {kind}"
    )

# FINAL TEST
def run_final_test(
    df: pd.DataFrame,
    ticker: str,
    winner: dict,
):

    test_df = (
        df[
            df["T1_Fold"]
            == FINAL_TEST_FOLD
        ]
        .copy()
        .reset_index(drop=True)
    )

    # IMPORTANT:
    # ใช้ winner/cap/hurdle จาก Validation โดยตรง
    # ห้ามคำนวณ cap ใหม่จาก Fold 3
    position = position_from_winner(
        test_df,
        winner,
    )

    bt, metrics = evaluate_position(
        test_df,
        position,
    )

    metrics.update(
        {
            "Ticker": ticker,
            "Strategy": winner[
                "Strategy"
            ],
            "Kind": winner["Kind"],
            "Cap": winner["Cap"],
            "Hurdle_Fraction": winner[
                "Hurdle_Fraction"
            ],
            "Hurdle": winner[
                "Hurdle"
            ],
        }
    )

    return bt, metrics

# MAIN
def main():

    all_data = []
    all_validation = []
    all_final = []
    all_winners = []

    print("=" * 72)
    print("TASK 4 TRADING - PLOY-V2 STYLE")
    print("=" * 72)

    for ticker in TICKERS:
        
        # Load OOS predictions
        df = load_task4_data(
            ticker
        )

        all_data.append(df)

        input_path = (
            RESULTS_DIR
            / f"{ticker}_task4_input.csv"
        )

        df.to_csv(
            input_path,
            index=False,
        )
        
        # Validation
        (
            validation_results,
            winner,
            bh_metrics,
        ) = run_validation(
            df,
            ticker,
        )

        all_validation.append(
            validation_results
        )

        all_winners.append(
            {
                "Ticker": ticker,
                "Strategy": winner[
                    "Strategy"
                ],
                "Kind": winner["Kind"],
                "Cap": winner["Cap"],
                "Hurdle_Fraction": winner[
                    "Hurdle_Fraction"
                ],
                "Hurdle": winner[
                    "Hurdle"
                ],
                "Validation_Sharpe": winner[
                    "Sharpe_Ratio"
                ],
                "Validation_Return_%": winner[
                    "Total_Return_%"
                ],
                "Validation_Trades": winner[
                    "Days_In_Market"
                ],
            }
        )

        validation_path = (
            RESULTS_DIR
            / f"{ticker}_strategy_validation.csv"
        )

        validation_results.to_csv(
            validation_path,
            index=False,
        )

        # Final Test
        final_bt, final_metrics = (
            run_final_test(
                df,
                ticker,
                winner,
            )
        )

        all_final.append(
            final_metrics
        )

        final_bt_path = (
            RESULTS_DIR
            / f"{ticker}_final_test_backtest.csv"
        )

        final_bt.to_csv(
            final_bt_path,
            index=False,
        )

        # Print
        print(f"\n{ticker}")
        print("-" * 72)

        print(
            f"Rows       : {len(df)}"
        )

        print(
            "Date range : "
            f"{df['Date'].min().date()}"
            " -> "
            f"{df['Date'].max().date()}"
        )

        print(
            f"Task1 cap  : "
            f"{winner['Cap']}"
        )

        print(
            f"Winner     : "
            f"{winner['Strategy']}"
        )

        print(
            "Val Sharpe : "
            f"{winner['Sharpe_Ratio']:.4f}"
        )

        print(
            "Val Return : "
            f"{winner['Total_Return_%']:.2f}%"
        )

        print(
            "Val Trades : "
            f"{winner['Days_In_Market']}"
        )

        print("\nFinal Test (Fold 3)")

        print(
            "Return     : "
            f"{final_metrics['Total_Return_%']:.2f}%"
        )

        print(
            "Sharpe     : "
            f"{final_metrics['Sharpe_Ratio']:.4f}"
        )

        print(
            "Max DD     : "
            f"{final_metrics['Max_Drawdown_%']:.2f}%"
        )

        print(
            "Active Days: "
            f"{final_metrics['Days_In_Market']}"
        )

        print(
            "Exposure   : "
            f"{final_metrics['Exposure_%']:.2f}%"
        )

        print(
            "Win Rate   : "
            f"{final_metrics['Win_Rate_%']:.2f}%"
        )

    # SAVE COMBINED INPUT
    combined = pd.concat(
        all_data,
        ignore_index=True,
    )

    combined.to_csv(
        RESULTS_DIR
        / "task4_input_all.csv",
        index=False,
    )

    # SAVE VALIDATION
    validation_all = pd.concat(
        all_validation,
        ignore_index=True,
    )

    validation_all.to_csv(
        RESULTS_DIR
        / "strategy_validation_all.csv",
        index=False,
    )

    # SAVE WINNERS
    winners_df = pd.DataFrame(
        all_winners
    )

    winners_df.to_csv(
        RESULTS_DIR
        / "strategy_winners.csv",
        index=False,
    )

    # SAVE FINAL TEST
    final_df = pd.DataFrame(
        all_final
    )

    final_df.to_csv(
        RESULTS_DIR
        / "final_test_results.csv",
        index=False,
    )
    
    # PRINT SUMMARY
    print("\n" + "=" * 72)
    print("VALIDATION WINNERS")
    print("=" * 72)

    print(
        winners_df.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("FINAL TEST - FOLD 3")
    print("=" * 72)

    print(
        final_df[
            [
                "Ticker",
                "Strategy",
                "Total_Return_%",
                "Sharpe_Ratio",
                "Max_Drawdown_%",
                "Days_In_Market",
                "Exposure_%",
                "Win_Rate_%",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nSaved:")
    print(
        RESULTS_DIR
        / "strategy_validation_all.csv"
    )
    print(
        RESULTS_DIR
        / "strategy_winners.csv"
    )
    print(
        RESULTS_DIR
        / "final_test_results.csv"
)


if __name__ == "__main__":
    main()