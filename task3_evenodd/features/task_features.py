"""
task3_evenodd/features/task_features.py
-------------------------------------------------------------------------
Feature Engineering เฉพาะสำหรับ Task 3: Even/Odd Classification (Y_EvenOdd)
เน้นตัวแปรกลุ่ม Microstructure (VWAP Spread, Volume Ratio), Orderflow Range และ High-frequency Volatility
-------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """ปรับแต่งและ map คอลัมน์จากไฟล์ CSV จริงให้อยู่ในมาตรฐานเดียวกัน ป้องกัน Data Leakage"""
    df = df.copy()
    if 'Price_1600' not in df.columns and 'Close' in df.columns:
        df['Price_1600'] = df['Close'].shift(1)
    if 'High_1600' not in df.columns and 'High' in df.columns:
        df['High_1600'] = df['High'].shift(1)
    if 'Low_1600' not in df.columns and 'Low' in df.columns:
        df['Low_1600'] = df['Low'].shift(1)
    if 'Volume_1600' not in df.columns and 'Volume' in df.columns:
        df['Volume_1600'] = df['Volume'].shift(1)
    if 'Close_prev' not in df.columns and 'Close' in df.columns:
        df['Close_prev'] = df['Close'].shift(1)
    if 'Adj_Close_prev' not in df.columns and 'Adj Close' in df.columns:
        df['Adj_Close_prev'] = df['Adj Close'].shift(1)
    return df


def calculate_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ VWAP Spread และ Volume Ratio 16:00 น."""
    df = df.copy()
    close_p = df['Price_1600']

    # 1. Price-VWAP Spread (Rolling 20D เพื่อ Stationary)
    rolling_pv = (close_p * df['Volume_1600']).rolling(window=20, min_periods=5).sum()
    rolling_v = df['Volume_1600'].rolling(window=20, min_periods=5).sum()
    df['VWAP_1600'] = rolling_pv / (rolling_v + 1e-9)
    df['Spread_VWAP'] = (close_p - df['VWAP_1600']) / (df['VWAP_1600'] + 1e-9) * 100

    # 2. Volume Ratio เทียบ 5 วัน
    vol_5d_mean = df['Volume_1600'].rolling(5).mean()
    df['Vol_Ratio_5D'] = df['Volume_1600'] / (vol_5d_mean + 1e-9)
    return df


def calculate_range_and_shadows(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ Range, Normalized Range และไส้เทียน"""
    df = df.copy()
    high_p = df['High_1600']
    low_p = df['Low_1600']
    open_p = df['Open']
    close_prev = df['Close_prev']
    close_p = df['Price_1600']

    df['Intraday_Range'] = (high_p - low_p) / (open_p + 1e-9) * 100

    # ATR & Norm Range
    tr1 = high_p - low_p
    tr2 = (high_p - close_prev).abs()
    tr3 = (low_p - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    df['ATR_14_Pct'] = (df['ATR_14'] / (close_p + 1e-9)) * 100
    df['Norm_Intraday_Range'] = (high_p - low_p) / (df['ATR_14'] + 1e-9)

    # Shadows
    body_max = np.maximum(open_p, close_p)
    body_min = np.minimum(open_p, close_p)
    df['Upper_Shadow'] = (high_p - body_max) / (open_p + 1e-9) * 100
    df['Lower_Shadow'] = (body_min - low_p) / (open_p + 1e-9) * 100
    df['Shadow_Ratio'] = (df['Upper_Shadow'] + 1e-5) / (df['Lower_Shadow'] + 1e-5)
    return df


def calculate_volatility_and_dynamics(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ Garman-Klass, Parkinson, Bollinger Bandwidth, Historical Vol, Returns, Velocity, RSI"""
    df = df.copy()
    high_p = df['High_1600']
    low_p = df['Low_1600']
    open_p = df['Open']
    close_p = df['Price_1600']
    close_prev = df['Close_prev']

    # Volatility Estimators
    log_hl = np.log(high_p / (low_p + 1e-9))
    log_co = np.log(close_p / (open_p + 1e-9))
    df['Garman_Klass_Vol'] = np.sqrt(np.maximum(0, 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)))
    df['Parkinson_Vol'] = np.sqrt(np.maximum(0, (log_hl ** 2) / (4 * np.log(2))))

    # Historical Vol & BB Bandwidth
    returns = close_p.pct_change()
    df['Volat_5D'] = returns.rolling(5).std() * np.sqrt(252) * 100

    sma20 = close_p.rolling(window=20).mean()
    std20 = close_p.rolling(window=20).std()
    upper_band = sma20 + (2 * std20)
    lower_band = sma20 - (2 * std20)
    df['BB_Bandwidth'] = (upper_band - lower_band) / (sma20 + 1e-9) * 100

    # Price Dynamics & Overnight Gap (Neutralizing Dividend Dilution via Adj Close)
    df['Intraday_Return'] = (close_p - open_p) / (open_p + 1e-9) * 100
    df['Overnight_Gap'] = (open_p - close_prev) / (close_prev + 1e-9) * 100
    if 'Adj_Close_prev' in df.columns and 'Adj Close' in df.columns:
        div_factor = df['Close_prev'] / (df['Adj_Close_prev'] + 1e-9)
        df['Adj_Overnight_Gap'] = (open_p * div_factor - close_prev) / (close_prev + 1e-9) * 100
    else:
        df['Adj_Overnight_Gap'] = df['Overnight_Gap']

    df['Lag1_Return'] = df['Intraday_Return'].shift(1)
    df['Price_Velocity'] = df['Intraday_Return'] - df['Lag1_Return']

    # ATC Reversal Pressure (Optiver style: Interaction between VWAP spread & Candlestick Shadows)
    df['Reversal_Pressure'] = df['Spread_VWAP'] * (df['Upper_Shadow'] - df['Lower_Shadow'])

    # RSI
    delta = close_p.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    df['RSI_14'] = 100 - (100 / (1 + rs))

    return df


def create_targets(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    """สร้าง Target Y_EvenOdd โดยแปลงราคาปิดจริงตามระดับ Tick Size"""
    df = df.copy()
    if 'Target_Even_Odd' in df.columns:
        df['Y_EvenOdd'] = df['Target_Even_Odd']
    elif 'Close_actual' in df.columns:
        scaled_price = np.round(df['Close_actual'] / tick_size).astype(int)
        df['Y_EvenOdd'] = (scaled_price % 2 == 0).astype(int)
    elif 'Close' in df.columns:
        scaled_price = np.round(df['Close'] / tick_size).astype(int)
        df['Y_EvenOdd'] = (scaled_price % 2 == 0).astype(int)
    return df


def calculate_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    คำนวณ Calendar Anomalies & Dividend Seasonality Features:
    - Day_of_Week: 0 (จันทร์) ถึง 4 (ศุกร์)
    - Is_Monday: เอฟเฟกต์วันจันทร์ (Monday Effect / Sentiment Reset หลังวันหยุด)
    - Is_Friday: เอฟเฟกต์วันศุกร์ (Friday Risk-Off / สถาบันลดความเสี่ยงก่อนวันหยุด)
    - Month: เดือน 1-12
    - Is_Dividend_Season: ฤดูกาลขึ้นเครื่องหมาย XD ของหุ้นไทย (ก.พ.-เม.ย. และ ส.ค.-ก.ย.)
    - Is_Month_End: ช่วงสิ้นเดือน (Window Dressing ของกองทุนสถาบัน วันที่ >= 25)
    """
    df = df.copy()
    if 'Date' in df.columns:
        date_series = pd.to_datetime(df['Date'])
        df['Day_of_Week'] = date_series.dt.dayofweek
        df['Is_Monday'] = (df['Day_of_Week'] == 0).astype(int)
        df['Is_Friday'] = (df['Day_of_Week'] == 4).astype(int)
        df['Month'] = date_series.dt.month
        df['Is_Dividend_Season'] = df['Month'].isin([2, 3, 4, 8, 9]).astype(int)
        df['Is_Month_End'] = (date_series.dt.day >= 25).astype(int)
    else:
        df['Day_of_Week'] = 2
        df['Is_Monday'] = 0
        df['Is_Friday'] = 0
        df['Month'] = 6
        df['Is_Dividend_Season'] = 0
        df['Is_Month_End'] = 0
    return df


def build_features(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    """รวมกระบวนการสร้าง Features ทั้งหมดสำหรับ Task 3"""
    df = prepare_dataframe(df)
    df = calculate_microstructure_features(df)
    df = calculate_range_and_shadows(df)
    df = calculate_volatility_and_dynamics(df)
    df = calculate_calendar_features(df)
    df = create_targets(df, tick_size=tick_size)
    return df.dropna().reset_index(drop=True)


TASK3_CALENDAR_FEATURES = [
    'Day_of_Week', 'Is_Monday', 'Is_Friday', 'Month', 'Is_Dividend_Season', 'Is_Month_End'
]


# ชุด Candidate Features เต็มก่อนการคัดเลือก (Input ของ feature_selection/select_features.py)
TASK3_ADVANC_CANDIDATE_FEATURES = [
    'Spread_VWAP', 'Vol_Ratio_5D', 'Upper_Shadow', 'Lower_Shadow',
    'Adj_Overnight_Gap', 'Intraday_Return', 'Price_Velocity', 'Volat_5D', 'ATR_14_Pct',
    'BB_Bandwidth', 'RSI_14', 'Reversal_Pressure', 'Is_Dividend_Season', 'Is_Month_End'
]

TASK3_KBANK_CANDIDATE_FEATURES = [
    'Spread_VWAP', 'Vol_Ratio_5D', 'Shadow_Ratio',
    'Norm_Intraday_Range', 'Garman_Klass_Vol', 'ATR_14_Pct',
    'Upper_Shadow', 'Lower_Shadow', 'Adj_Overnight_Gap', 'Intraday_Return',
    'Reversal_Pressure', 'Is_Dividend_Season', 'Is_Month_End'
]


# Feature Columns สำหรับแต่ละหุ้นใน Task 3 (คัดด้วย feature_selection/select_features.py: Backward Elimination จุด Min Validation Loss บน Fold 1 Train):
TASK3_ADVANC_FEATURES = [
    'Upper_Shadow',
    'Adj_Overnight_Gap',
    'Price_Velocity',
    'BB_Bandwidth',
    'Is_Dividend_Season'
]

TASK3_KBANK_FEATURES = [
    'Spread_VWAP',
    'Vol_Ratio_5D',
    'Adj_Overnight_Gap',
    'Reversal_Pressure'
]


def get_feature_columns(ticker: str) -> list:
    """คืนค่าลิสต์ Feature columns เฉพาะสำหรับแต่ละหุ้นใน Task 3"""
    ticker_clean = str(ticker).upper().strip()
    if 'ADVANC' in ticker_clean:
        return TASK3_ADVANC_FEATURES
    elif 'KBANK' in ticker_clean:
        return TASK3_KBANK_FEATURES
    return TASK3_ADVANC_FEATURES


def compute_sample_weights(df: pd.DataFrame, tick_size: float = 1.00) -> np.ndarray:
    """
    คำนวณ Return-Attributed Sample Weights (López de Prado) เพื่อลดทอน Sideways Noise:
    - วันที่ราคาขยับ <= 1 ช่อง ได้น้ำหนัก 0.3 - 0.5 เพื่อไม่ให้ Gradient Overfit กับ Random Noise
    - วันที่ราคามีเทรนด์หรือขยับชัดเจน ได้น้ำหนักเต็ม 1.0
    """
    move = (df['Price_1600'] - df['Open']).abs()
    ticks_moved = move / tick_size
    weights = np.clip(0.3 + 0.35 * ticks_moved, 0.3, 1.0)
    return weights.values
