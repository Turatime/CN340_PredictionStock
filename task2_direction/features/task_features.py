"""
task2_direction/features/task_features.py
-------------------------------------------------------------------------
Feature Engineering เฉพาะสำหรับ Task 2: Direction Classification (Y_Direction)
เน้นตัวแปรกลุ่ม Momentum Oscillators (Stoch, CCI, RSI, MACD), Candlestick Shadows และ Price Action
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
    return df


def calculate_momentum_oscillators(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ RSI, MACD, Stochastic (%K, %D), CCI 20 และ ROC"""
    df = df.copy()
    high_p = df['High_1600']
    low_p = df['Low_1600']
    close_p = df['Price_1600']

    # 1. RSI 14
    delta = close_p.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    df['RSI_14'] = 100 - (100 / (1 + rs))

    # 2. MACD
    ema12 = close_p.ewm(span=12, adjust=False).mean()
    ema26 = close_p.ewm(span=26, adjust=False).mean()
    df['MACD_Line'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD_Line'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD_Line'] - df['MACD_Signal']

    # 3. Stochastic Oscillator (14, 3, 3)
    low14 = low_p.rolling(14).min()
    high14 = high_p.rolling(14).max()
    df['Stoch_K'] = 100 * (close_p - low14) / (high14 - low14 + 1e-9)
    df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

    # 4. CCI 20
    tp = (high_p + low_p + close_p) / 3.0
    tp_sma = tp.rolling(20).mean()
    tp_mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    df['CCI_20'] = (tp - tp_sma) / (0.015 * tp_mad + 1e-9)

    # 5. ROC
    df['ROC_1D'] = close_p.pct_change(1) * 100
    df['ROC_3D'] = close_p.pct_change(3) * 100
    df['ROC_5D'] = close_p.pct_change(5) * 100

    return df


def calculate_candlestick_and_action(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณไส้เทียน (Shadows) และ Price Action"""
    df = df.copy()
    body_max = np.maximum(df['Open'], df['Price_1600'])
    body_min = np.minimum(df['Open'], df['Price_1600'])

    df['Upper_Shadow'] = (df['High_1600'] - body_max) / (df['Open'] + 1e-9) * 100
    df['Lower_Shadow'] = (body_min - df['Low_1600']) / (df['Open'] + 1e-9) * 100
    df['Shadow_Ratio'] = (df['Upper_Shadow'] + 1e-5) / (df['Lower_Shadow'] + 1e-5)

    df['Intraday_Return'] = (df['Price_1600'] - df['Open']) / (df['Open'] + 1e-9) * 100
    df['Overnight_Gap'] = (df['Open'] - df['Close_prev']) / (df['Close_prev'] + 1e-9) * 100
    df['Intraday_Range'] = (df['High_1600'] - df['Low_1600']) / (df['Open'] + 1e-9) * 100

    df['Lag1_Return'] = df['Intraday_Return'].shift(1)
    df['Price_Velocity'] = df['Intraday_Return'] - df['Lag1_Return']
    return df


def calculate_volatility_and_microstructure(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ ATR, Range Normalization, VWAP Spread, Garman-Klass, Parkinson, EMA Distance"""
    df = df.copy()
    high_p = df['High_1600']
    low_p = df['Low_1600']
    close_prev = df['Close_prev']
    open_p = df['Open']
    close_p = df['Price_1600']

    # ATR & Norm Range
    tr1 = high_p - low_p
    tr2 = (high_p - close_prev).abs()
    tr3 = (low_p - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    df['ATR_14_Pct'] = (df['ATR_14'] / (close_p + 1e-9)) * 100
    df['Norm_Intraday_Range'] = (high_p - low_p) / (df['ATR_14'] + 1e-9)

    # Volatility Estimators
    log_hl = np.log(high_p / (low_p + 1e-9))
    log_co = np.log(close_p / (open_p + 1e-9))
    df['Garman_Klass_Vol'] = np.sqrt(np.maximum(0, 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)))
    df['Parkinson_Vol'] = np.sqrt(np.maximum(0, (log_hl ** 2) / (4 * np.log(2))))

    # VWAP Spread (Rolling 20D เพื่อ Stationary) & Vol Ratio
    rolling_pv = (close_p * df['Volume_1600']).rolling(window=20, min_periods=5).sum()
    rolling_v = df['Volume_1600'].rolling(window=20, min_periods=5).sum()
    df['VWAP_1600'] = rolling_pv / (rolling_v + 1e-9)
    df['Spread_VWAP'] = (close_p - df['VWAP_1600']) / (df['VWAP_1600'] + 1e-9) * 100
    vol_5d_mean = df['Volume_1600'].rolling(5).mean()
    df['Vol_Ratio_5D'] = df['Volume_1600'] / (vol_5d_mean + 1e-9)

    # EMA Distance & BB PercentB
    ema5 = close_p.ewm(span=5, adjust=False).mean()
    ema10 = close_p.ewm(span=10, adjust=False).mean()
    df['Dist_EMA5'] = (close_p - ema5) / ema5 * 100
    df['Dist_EMA10'] = (close_p - ema10) / ema10 * 100

    sma20 = close_p.rolling(window=20).mean()
    std20 = close_p.rolling(window=20).std()
    upper_band = sma20 + (2 * std20)
    lower_band = sma20 - (2 * std20)
    df['BB_PercentB'] = (close_p - lower_band) / (upper_band - lower_band + 1e-9)
    return df


def create_targets(df: pd.DataFrame) -> pd.DataFrame:
    """สร้าง Target Y_Direction"""
    df = df.copy()
    if 'Target_Up_Down' in df.columns:
        df['Y_Direction'] = df['Target_Up_Down']
    elif 'Close_actual' in df.columns:
        df['Y_Direction'] = (df['Close_actual'] > df['Price_1600']).astype(int)
    elif 'Close' in df.columns:
        df['Y_Direction'] = (df['Close'] > df['Close_prev']).astype(int)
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
    """รวมกระบวนการสร้าง Features ทั้งหมดสำหรับ Task 2"""
    df = prepare_dataframe(df)
    df = calculate_momentum_oscillators(df)
    df = calculate_candlestick_and_action(df)
    df = calculate_volatility_and_microstructure(df)
    df = calculate_calendar_features(df)
    df = create_targets(df)
    return df.dropna().reset_index(drop=True)


TASK2_CALENDAR_FEATURES = [
    'Day_of_Week', 'Is_Monday', 'Is_Friday', 'Month', 'Is_Dividend_Season', 'Is_Month_End'
]


# ชุด Candidate Features เต็มก่อนการคัดเลือก (Input ของ feature_selection/select_features.py)
TASK2_ADVANC_CANDIDATE_FEATURES = [
    'Stoch_K', 'RSI_14', 'MACD_Hist', 'Price_Velocity',
    'Upper_Shadow', 'Lower_Shadow', 'Overnight_Gap', 'Intraday_Return',
    'ROC_1D', 'ROC_3D', 'ROC_5D', 'Dist_EMA5', 'Dist_EMA10', 'Lag1_Return', 'BB_PercentB'
]

TASK2_KBANK_CANDIDATE_FEATURES = [
    'RSI_14', 'MACD_Hist', 'ROC_1D', 'ROC_3D', 'Price_Velocity',
    'Upper_Shadow', 'Lower_Shadow', 'Shadow_Ratio', 'Overnight_Gap',
    'Intraday_Return', 'Norm_Intraday_Range',
    'Garman_Klass_Vol', 'Parkinson_Vol', 'Spread_VWAP', 'Vol_Ratio_5D', 'Lag1_Return'
]


# Feature Columns สำหรับแต่ละหุ้นใน Task 2 (คัดด้วย feature_selection/select_features.py: Backward Elimination จุด Min Validation Loss บน Fold 1 Train):
TASK2_ADVANC_FEATURES = [
    'RSI_14',
    'MACD_Hist',
    'Price_Velocity',
    'Upper_Shadow',
    'Overnight_Gap',
    'ROC_1D',
    'Lag1_Return'
]

TASK2_KBANK_FEATURES = [
    'RSI_14',
    'MACD_Hist',
    'Overnight_Gap',
    'Norm_Intraday_Range',
    'Garman_Klass_Vol'
]


def get_feature_columns(ticker: str) -> list:
    """คืนค่าลิสต์ Feature columns เฉพาะสำหรับแต่ละหุ้นใน Task 2"""
    ticker_clean = str(ticker).upper().strip()
    if 'ADVANC' in ticker_clean:
        return TASK2_ADVANC_FEATURES
    elif 'KBANK' in ticker_clean:
        return TASK2_KBANK_FEATURES
    return TASK2_ADVANC_FEATURES
