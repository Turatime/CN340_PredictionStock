"""
task1_price/features/task_features.py
-------------------------------------------------------------------------
Feature Engineering เฉพาะสำหรับ Task 1: Exact Price Regression (Y_Price)
เน้นตัวแปรกลุ่ม Trend (EMA), Volatility (ATR, BB), Lagged Returns และ Microstructure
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


def calculate_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ EMA, SMA และระยะห่างจากเส้นค่าเฉลี่ยเคลื่อนที่"""
    df = df.copy()
    df['EMA_5'] = df['Price_1600'].ewm(span=5, adjust=False).mean()
    df['EMA_10'] = df['Price_1600'].ewm(span=10, adjust=False).mean()
    df['EMA_20'] = df['Price_1600'].ewm(span=20, adjust=False).mean()

    df['Dist_EMA5'] = (df['Price_1600'] - df['EMA_5']) / df['EMA_5'] * 100
    df['Dist_EMA10'] = (df['Price_1600'] - df['EMA_10']) / df['EMA_10'] * 100
    df['Dist_EMA20'] = (df['Price_1600'] - df['EMA_20']) / df['EMA_20'] * 100
    df['EMA_Cross_5_20'] = (df['EMA_5'] - df['EMA_20']) / df['EMA_20'] * 100

    for w in [5, 20]:
        df[f'SMA_{w}'] = df['Price_1600'].rolling(w).mean()
        df[f'Price_vs_SMA{w}'] = (df['Price_1600'] - df[f'SMA_{w}']) / df[f'SMA_{w}'] * 100
    return df


def calculate_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ Bollinger Bands, ATR, Historical Volatility, Garman-Klass, Parkinson"""
    df = df.copy()
    # Bollinger Bands
    sma20 = df['Price_1600'].rolling(window=20).mean()
    std20 = df['Price_1600'].rolling(window=20).std()
    upper_band = sma20 + (2 * std20)
    lower_band = sma20 - (2 * std20)
    df['BB_PercentB'] = (df['Price_1600'] - lower_band) / (upper_band - lower_band + 1e-9)
    df['BB_Bandwidth'] = (upper_band - lower_band) / (sma20 + 1e-9) * 100

    # Historical Volatility
    returns = df['Price_1600'].pct_change()
    df['Volat_5D'] = returns.rolling(5).std() * np.sqrt(252) * 100
    df['Volat_20D'] = returns.rolling(20).std() * np.sqrt(252) * 100

    # ATR & Normalized Intraday Range
    high_p = df['High_1600']
    low_p = df['Low_1600']
    close_prev = df['Close_prev']
    tr1 = high_p - low_p
    tr2 = (high_p - close_prev).abs()
    tr3 = (low_p - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    df['ATR_14_Pct'] = (df['ATR_14'] / (df['Price_1600'] + 1e-9)) * 100
    df['Norm_Intraday_Range'] = (df['High_1600'] - df['Low_1600']) / (df['ATR_14'] + 1e-9)

    # Garman-Klass & Parkinson Volatility
    open_p = df['Open']
    close_p = df['Price_1600']
    log_hl = np.log(high_p / (low_p + 1e-9))
    log_co = np.log(close_p / (open_p + 1e-9))
    df['Garman_Klass_Vol'] = np.sqrt(np.maximum(0, 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)))
    df['Parkinson_Vol'] = np.sqrt(np.maximum(0, (log_hl ** 2) / (4 * np.log(2))))
    return df


def calculate_return_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณผลตอบแทนย้อนหลัง (Lags) และ ROC"""
    df = df.copy()
    df['ROC_1D'] = df['Price_1600'].pct_change(1) * 100
    df['ROC_3D'] = df['Price_1600'].pct_change(3) * 100
    df['ROC_5D'] = df['Price_1600'].pct_change(5) * 100
    df['ROC_10D'] = df['Price_1600'].pct_change(10) * 100

    df['Intraday_Return'] = (df['Price_1600'] - df['Open']) / (df['Open'] + 1e-9) * 100
    df['Overnight_Gap'] = (df['Open'] - df['Close_prev']) / (df['Close_prev'] + 1e-9) * 100

    df['Lag1_Return'] = df['Intraday_Return'].shift(1)
    df['Lag2_Return'] = df['Intraday_Return'].shift(2)
    df['Lag3_Return'] = df['Intraday_Return'].shift(3)
    df['Price_Velocity'] = df['Intraday_Return'] - df['Lag1_Return']

    df['Momentum_10D'] = (df['Price_1600'] - df['Price_1600'].shift(10)) / (df['Price_1600'].shift(10) + 1e-9) * 100
    df['Momentum_20D'] = (df['Price_1600'] - df['Price_1600'].shift(20)) / (df['Price_1600'].shift(20) + 1e-9) * 100
    return df


def calculate_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ Volume Ratio และ Spread VWAP (Rolling 20D)"""
    df = df.copy()
    pv = df['Price_1600'] * df['Volume_1600']
    rolling_pv = pv.rolling(window=20, min_periods=5).sum()
    rolling_v = df['Volume_1600'].rolling(window=20, min_periods=5).sum()
    df['VWAP_1600'] = rolling_pv / (rolling_v + 1e-9)
    df['Spread_VWAP'] = (df['Price_1600'] - df['VWAP_1600']) / (df['VWAP_1600'] + 1e-9) * 100

    vol_5d_mean = df['Volume_1600'].rolling(5).mean()
    df['Vol_Ratio_5D'] = df['Volume_1600'] / (vol_5d_mean + 1e-9)
    return df


def create_targets(df: pd.DataFrame) -> pd.DataFrame:
    """สร้าง Target Y_Price และ Y_Price_Return"""
    df = df.copy()
    if 'Target_Close_Price' in df.columns:
        df['Y_Price'] = df['Target_Close_Price']
    elif 'Close_actual' in df.columns:
        df['Y_Price'] = df['Close_actual']
    else:
        # Fallback: ใช้ Close (ราคาปิดวันเดียวกัน) ไม่ใช่ Price_1600=Close.shift(1)
        # เพื่อป้องกัน Silent Data Leakage กรณี CSV ไม่มีคอลัมน์ target พิเศษ
        df['Y_Price'] = df['Close']

    # Return Target เพื่อป้องกันปัญหา Trend / Non-stationarity
    df['Y_Price_Return'] = (df['Y_Price'] - df['Close_prev']) / (df['Close_prev'] + 1e-9)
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


def calculate_sota_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    คำนวณ Kaggle Optiver Auction Dynamics Features สำหรับ ADVANC (Zero Data Leakage)
    คำนวณจากข้อมูล ณ 16:00 น. เท่านั้น ปราศจากตัวแปร rolling ยาวที่ทำให้เสียวันเทรด
    """
    df = df.copy()
    # Kaggle Optiver: Market Urgency & Auction Dynamics
    df['Market_Urgency'] = df['Norm_Intraday_Range'] * df['Vol_Ratio_5D']
    df['Vol_Regime_Ratio'] = df['Volat_5D'] / (df['Volat_20D'] + 1e-9)
    df['Price_Acceleration'] = df['ROC_1D'] - (df['ROC_3D'] / 3.0)
    df['VWAP_Slope'] = df['Spread_VWAP'] - df['Spread_VWAP'].shift(1).fillna(0)

    return df


def build_features(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    """รวมกระบวนการสร้าง Features ทั้งหมดสำหรับ Task 1 พร้อม SOTA Features"""
    df = prepare_dataframe(df)
    df = calculate_trend_features(df)
    df = calculate_volatility_features(df)
    df = calculate_return_lag_features(df)
    df = calculate_microstructure_features(df)
    df = calculate_sota_features(df)
    df = calculate_calendar_features(df)
    df = create_targets(df)
    return df.dropna().reset_index(drop=True)


TASK1_CALENDAR_FEATURES = [
    'Day_of_Week', 'Is_Monday', 'Is_Friday', 'Month', 'Is_Dividend_Season', 'Is_Month_End'
]


# ชุด Candidate Features เต็มก่อนการคัดเลือก (Input ของ feature_selection/select_features.py)
TASK1_ADVANC_CANDIDATE_FEATURES = [
    'Dist_EMA5', 'Dist_EMA10', 'Dist_EMA20', 'EMA_Cross_5_20',
    'BB_PercentB', 'BB_Bandwidth', 'Volat_5D', 'Volat_20D',
    'Lag1_Return', 'Lag2_Return', 'Lag3_Return', 'ROC_1D', 'ROC_3D',
    'Overnight_Gap', 'Intraday_Return', 'Price_Velocity',
    'Market_Urgency', 'Vol_Regime_Ratio', 'Price_Acceleration', 'VWAP_Slope'
]

TASK1_KBANK_CANDIDATE_FEATURES = [
    'Dist_EMA5', 'Dist_EMA10', 'Dist_EMA20', 'EMA_Cross_5_20',
    'BB_PercentB', 'BB_Bandwidth', 'Volat_5D', 'Volat_20D',
    'Lag1_Return', 'Lag2_Return', 'Lag3_Return', 'ROC_1D', 'ROC_3D',
    'Overnight_Gap', 'Intraday_Return', 'Price_Velocity',
    'Price_vs_SMA5', 'Price_vs_SMA20', 'ROC_5D', 'ROC_10D'
]


# Feature Columns สำหรับแต่ละหุ้นใน Task 1 (คัดด้วย feature_selection/select_features.py: Backward Elimination จุด Min Validation Loss บน Fold 1 Train):
TASK1_ADVANC_FEATURES = [
    'Volat_20D',
    'Overnight_Gap'
]


TASK1_KBANK_FEATURES = [
    'Volat_20D',
    'Overnight_Gap'
]


def get_feature_columns(ticker: str) -> list:
    """คืนค่าลิสต์ Feature columns เฉพาะสำหรับหุ้นแต่ละตัวใน Task 1"""
    ticker_clean = str(ticker).upper().strip()
    if 'ADVANC' in ticker_clean:
        return TASK1_ADVANC_FEATURES
    elif 'KBANK' in ticker_clean:
        return TASK1_KBANK_FEATURES
    return TASK1_ADVANC_FEATURES

