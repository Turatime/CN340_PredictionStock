import numpy as np
import pandas as pd

# BUY & HOLD
def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        1.0,
        index=df.index,
        name="Position",
    )

# TASK 1: CONTINUOUS POSITION
def task1_continuous(
    df: pd.DataFrame,
    cap: float,
) -> pd.Series:
    """
    ploy-v2 logic:

    position = clip(predicted_return / cap, -1, 1)

    cap ต้องคำนวณจาก Validation เท่านั้น
    """

    if cap <= 0:
        return pd.Series(
            0.0,
            index=df.index,
            name="Position",
        )

    position = np.clip(
        df["Pred_Return_%"].astype(float) / cap,
        -1.0,
        1.0,
    )

    return pd.Series(
        position,
        index=df.index,
        name="Position",
    )

# TASK 1: HURDLE
def task1_hurdle(
    df: pd.DataFrame,
    hurdle: float,
) -> pd.Series:
    """
    ถ้า abs(predicted return) >= hurdle:
        position = sign(predicted return)

    ไม่ผ่าน:
        position = 0
    """

    signal = df["Pred_Return_%"].astype(float)

    position = np.where(
        np.abs(signal) >= hurdle,
        np.sign(signal),
        0.0,
    )

    return pd.Series(
        position,
        index=df.index,
        name="Position",
    )

# TASK 2: CONTINUOUS POSITION
def task2_continuous(
    df: pd.DataFrame,
) -> pd.Series:
    """
    ploy-v2 logic:

    signal = (P(up) - 0.5) * 2
    """

    position = (
        df["Prob_Up"].astype(float) - 0.5
    ) * 2.0

    position = position.clip(-1.0, 1.0)

    return position.rename("Position")

# TASK 2: HURDLE
def task2_hurdle(
    df: pd.DataFrame,
    hurdle: float,
) -> pd.Series:
    """
    signal = (P(up) - 0.5) * 2

    ถ้า abs(signal) >= hurdle:
        position = sign(signal)

    ไม่ผ่าน:
        position = 0
    """

    signal = (
        df["Prob_Up"].astype(float) - 0.5
    ) * 2.0

    position = np.where(
        np.abs(signal) >= hurdle,
        np.sign(signal),
        0.0,
    )

    return pd.Series(
        position,
        index=df.index,
        name="Position",
    )