import numpy as np
import pandas as pd


def calculate_metrics(
    df: pd.DataFrame,
    initial_capital: float = 100_000.0,
) -> dict:
    """
    คำนวณ Performance Metrics ของ Trading Strategy
    จากผลลัพธ์ที่ได้จาก backtest.py
    """

    required_columns = [
        "Strategy_Return",
        "Equity",
        "Position",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    returns = df["Strategy_Return"].fillna(0.0)

    # Total Return
    final_equity = float(df["Equity"].iloc[-1])

    total_return = (
        final_equity / initial_capital - 1.0
    )

    # Sharpe Ratio
    return_std = returns.std(ddof=1)

    if return_std > 0:
        sharpe_ratio = (
            returns.mean() / return_std
        ) * np.sqrt(252)
    else:
        sharpe_ratio = 0.0

    # Maximum Drawdown
    # เพิ่ม Initial Capital เป็นจุดเริ่มต้นของ Equity Curve
    # เพื่อให้ขาดทุนจาก trade แรกถูกนับเป็น Drawdown ด้วย
    equity = pd.concat(
    [
        pd.Series([initial_capital], dtype=float),
        df["Equity"].reset_index(drop=True),
    ],
    ignore_index=True,
    )

    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1.0

    max_drawdown = drawdown.min()

    # Days in Market
    # นับทั้ง Long และ Short
    days_in_market = int(
    (df["Position"] != 0).sum()
    )

    total_days = len(df)

    exposure = (
        days_in_market / total_days
        if total_days > 0
        else 0.0
    )

    # Win Rate
    active_days = df[
        df["Position"] != 0
    ]

    if len(active_days) > 0:
        win_rate = (
            active_days["Strategy_Return"] > 0
        ).mean()
    else:
        win_rate = 0.0

    # Result
    return {
        "Initial_Capital": initial_capital,
        "Final_Equity": final_equity,
        "Total_Return_%": total_return * 100,
        "Sharpe_Ratio": sharpe_ratio,
        "Max_Drawdown_%": max_drawdown * 100,
        "Days_In_Market": days_in_market,
        "Total_Days": total_days,
        "Exposure_%": exposure * 100,
        "Win_Rate_%": win_rate * 100,
    }