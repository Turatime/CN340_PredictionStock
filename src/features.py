"""
src/features.py
-------------------------------------------------------------------------
โมดูลคำนวณ Feature Engineering และ Technical Indicators ณ เวลา 16:00 น.
รองรับโครงสร้างคอลัมน์ของไฟล์ CSV จริง (ADVANC & KBANK)

คอลัมน์ใน CSV จริง:
- Date, Adj Close, Close, High, Low, Open, Volume
- Target_Even_Odd, Target_Up_Down, Target_Close_Price
-------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd


def prepare_real_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    ปรับแต่งและ map คอลัมน์จากไฟล์ CSV จริงให้อยู่ในมาตรฐานเดียวกัน
    """
    df = df.copy()
    
    # หากไม่มี Price_1600 ให้ใช้ราคาปิดเมื่อวาน (Close_prev) เพื่อป้องกัน Data Leakage 100% จากราคาปิด 16:30 น. ของวันนี้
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


def calculate_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณอินดิเคเตอร์หมวด Momentum: RSI, MACD, ROC"""
    df = df.copy()
    
    # 1. RSI 14 วัน
    delta = df['Price_1600'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    df['RSI_14'] = 100 - (100 / (1 + rs))

    # 2. MACD (12, 26, 9)
    ema12 = df['Price_1600'].ewm(span=12, adjust=False).mean()
    ema26 = df['Price_1600'].ewm(span=26, adjust=False).mean()
    df['MACD_Line'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD_Line'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD_Line'] - df['MACD_Signal']

    # 3. Rate of Change (ROC 1, 3, 5 วัน)
    df['ROC_1D'] = df['Price_1600'].pct_change(1) * 100
    df['ROC_3D'] = df['Price_1600'].pct_change(3) * 100
    df['ROC_5D'] = df['Price_1600'].pct_change(5) * 100

    return df


def calculate_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณอินดิเคเตอร์หมวด Trend: EMA, Moving Average Spreads"""
    df = df.copy()

    # Exponential Moving Averages (5, 10, 20 วัน)
    df['EMA_5'] = df['Price_1600'].ewm(span=5, adjust=False).mean()
    df['EMA_10'] = df['Price_1600'].ewm(span=10, adjust=False).mean()
    df['EMA_20'] = df['Price_1600'].ewm(span=20, adjust=False).mean()

    # ระยะห่างจากค่าเฉลี่ย (% Distance to EMA)
    df['Dist_EMA5'] = (df['Price_1600'] - df['EMA_5']) / df['EMA_5'] * 100
    df['Dist_EMA10'] = (df['Price_1600'] - df['EMA_10']) / df['EMA_10'] * 100
    df['Dist_EMA20'] = (df['Price_1600'] - df['EMA_20']) / df['EMA_20'] * 100

    # Trend Crossings
    df['EMA_Cross_5_20'] = (df['EMA_5'] - df['EMA_20']) / df['EMA_20'] * 100

    return df


def calculate_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณอินดิเคเตอร์หมวด Volatility: Bollinger Bands, ATR"""
    df = df.copy()

    # 1. Bollinger Bands (20, 2)
    sma20 = df['Price_1600'].rolling(window=20).mean()
    std20 = df['Price_1600'].rolling(window=20).std()
    upper_band = sma20 + (2 * std20)
    lower_band = sma20 - (2 * std20)

    df['BB_PercentB'] = (df['Price_1600'] - lower_band) / (upper_band - lower_band + 1e-9)
    df['BB_Bandwidth'] = (upper_band - lower_band) / (sma20 + 1e-9) * 100

    # 2. Historical Volatility (Rolling Std of returns 5, 20 วัน)
    returns = df['Price_1600'].pct_change()
    df['Volat_5D'] = returns.rolling(5).std() * np.sqrt(252) * 100
    df['Volat_20D'] = returns.rolling(20).std() * np.sqrt(252) * 100

    return df


def calculate_volume_microstructure(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณอินดิเคเตอร์หมวด Volume & VWAP 16:00 น."""
    df = df.copy()

    # 1. Price-VWAP Spread 16:00 น.
    cum_pv = (df['Price_1600'] * df['Volume_1600']).cumsum()
    cum_v = df['Volume_1600'].cumsum()
    df['VWAP_1600'] = cum_pv / (cum_v + 1e-9)
    df['Spread_VWAP'] = (df['Price_1600'] - df['VWAP_1600']) / (df['VWAP_1600'] + 1e-9) * 100

    # 2. Volume Ratio 16:00 น. (เทียบโวลุ่มสะสมวันนี้กับค่าเฉลี่ย 5 วัน)
    vol_5d_mean = df['Volume_1600'].rolling(5).mean()
    df['Vol_Ratio_5D'] = df['Volume_1600'] / (vol_5d_mean + 1e-9)

    return df


def calculate_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณ Price Action & Lag Features"""
    df = df.copy()

    # 1. Intraday Return & Overnight Gap
    df['Intraday_Return'] = (df['Price_1600'] - df['Open']) / (df['Open'] + 1e-9) * 100
    df['Overnight_Gap'] = (df['Open'] - df['Close_prev']) / (df['Close_prev'] + 1e-9) * 100
    df['Intraday_Range'] = (df['High_1600'] - df['Low_1600']) / (df['Open'] + 1e-9) * 100

    # 2. Shadows (ไส้เทียนบนและล่าง ณ 16:00 น.)
    body_max = np.maximum(df['Open'], df['Price_1600'])
    body_min = np.minimum(df['Open'], df['Price_1600'])
    df['Upper_Shadow'] = (df['High_1600'] - body_max) / (df['Open'] + 1e-9) * 100
    df['Lower_Shadow'] = (body_min - df['Low_1600']) / (df['Open'] + 1e-9) * 100

    # 3. Lag Features (Shifted 1-3 วัน)
    df['Lag1_Return'] = df['Intraday_Return'].shift(1)
    df['Lag2_Return'] = df['Intraday_Return'].shift(2)
    df['Lag3_Return'] = df['Intraday_Return'].shift(3)

    return df


def create_target_variables(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    """
    สร้างและตั้งชื่อคอลัมน์ Target Y ให้ตรงกับชื่อมาตรฐาน
    """
    df = df.copy()

    # ถ้ามี Target คอลัมน์จาก CSV จริงอยู่แล้ว ให้ map เข้าชื่อมาตรฐาน
    if 'Target_Close_Price' in df.columns:
        df['Y_Price'] = df['Target_Close_Price']
    elif 'Close_actual' in df.columns:
        df['Y_Price'] = df['Close_actual']
    else:
        df['Y_Price'] = df['Price_1600']

    # Target เปอร์เซ็นต์การเปลี่ยนแปลงของราคาเทียบกับวันก่อนหน้า (แก้ปัญหา Regime Shift 100%)
    df['Y_Price_Return'] = (df['Y_Price'] - df['Close_prev']) / (df['Close_prev'] + 1e-9)

    if 'Target_Up_Down' in df.columns:
        df['Y_Direction'] = df['Target_Up_Down']
    elif 'Close_actual' in df.columns:
        df['Y_Direction'] = (df['Close_actual'] > df['Price_1600']).astype(int)

    if 'Target_Even_Odd' in df.columns:
        df['Y_EvenOdd'] = df['Target_Even_Odd']
    elif 'Close_actual' in df.columns:
        scaled_price = np.round(df['Close_actual'] / tick_size).astype(int)
        df['Y_EvenOdd'] = (scaled_price % 2 == 0).astype(int)

    return df


def build_feature_pipeline(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    """
    ฟังก์ชันหลักในการรัน Feature Engineering ทั้งหมดตามลำดับ
    """
    df = prepare_real_dataframe(df)
    df = calculate_momentum_indicators(df)
    df = calculate_trend_indicators(df)
    df = calculate_volatility_indicators(df)
    df = calculate_volume_microstructure(df)
    df = calculate_price_action_features(df)
    df = create_target_variables(df, tick_size=tick_size)

    # ตัดค่าว่าง NaN ที่เกิดจากการคำนวณ Rolling/Shift ย้อนหลัง
    df_clean = df.dropna().reset_index(drop=True)
    return df_clean


# ลิสต์ของตัวแปรต้น X ทั้งหมดสำหรับนำไปเทรนโมเดล (ไม่มี Data Leakage 100%)
FEATURE_COLUMNS = [
    'RSI_14', 'MACD_Line', 'MACD_Signal', 'MACD_Hist', 'ROC_1D', 'ROC_3D', 'ROC_5D',
    'Dist_EMA5', 'Dist_EMA10', 'Dist_EMA20', 'EMA_Cross_5_20',
    'BB_PercentB', 'BB_Bandwidth', 'Volat_5D', 'Volat_20D',
    'Spread_VWAP', 'Vol_Ratio_5D',
    'Intraday_Return', 'Overnight_Gap', 'Intraday_Range', 'Upper_Shadow', 'Lower_Shadow',
    'Lag1_Return', 'Lag2_Return', 'Lag3_Return'
]
