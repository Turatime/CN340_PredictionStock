import pandas as pd


def run_backtest(
    df: pd.DataFrame,
    position_column: str,
    initial_capital: float = 100_000.0,
) -> pd.DataFrame:
    """
    Backtest แบบ Long / Short

    Position:
        +1.0 = Long 100%
        0.0 = Flat / ไม่ถือสถานะ
        -1.0 = Short 100%

    รองรับ Continuous Position ระหว่าง -1.0 ถึง +1.0
    ตาม Task 4 logic ของ ploy-v2

    Actual_Return_%:
        ผลตอบแทนจริงจากราคาวันปัจจุบัน -> ราคาวันถัดไป
        ซึ่งมาจาก OOS dataset ของ Task 1
    """

    result = df.copy()

    # Validation
    required_columns = [
        "Date",
        "Actual_Return_%",
        position_column,
    ]

    missing = [
        col for col in required_columns
        if col not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Position
    result["Position"] = (
        result[position_column]
        .fillna(0.0)
        .astype(float)
    )

    # ป้องกันค่าหลุดจากช่วง Long/Cash
    result["Position"] = result["Position"].clip(-1.0, 1.0)

    # Market Return
    # CSV เก็บเป็นเปอร์เซ็นต์ เช่น
    # 1.25 = +1.25%
    # จึงหาร 100 ก่อนคำนวณ
    result["Market_Return"] = (
        result["Actual_Return_%"].astype(float) / 100.0
    )

    # Strategy Return
    result["Strategy_Return"] = (
        result["Position"]
        * result["Market_Return"]
    )

    # Equity Curve
    result["Equity"] = (
        initial_capital
        * (1.0 + result["Strategy_Return"]).cumprod()
    )

    # Daily P/L
    result["PnL"] = (
        result["Equity"]
        .diff()
        .fillna(result["Equity"] - initial_capital)
    )

    return result