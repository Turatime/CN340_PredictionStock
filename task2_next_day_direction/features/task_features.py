"""
task2_next_day_direction/features/task_features.py
-------------------------------------------------------------------------
Feature Engineering สำหรับการทำนายทิศทางราคาล่วงหน้า 1 วัน (Next-Day Direction Up/Down)
ณ สิ้นวันทำการ t (16:30 น.) ทำนายว่าราคาปิดของวันทำการถัดไป (Close_{t+1})
จะสูงกว่าราคาปิดของวันนี้ (Close_t) หรือไม่ (1 = ขึ้น / Up, 0 = ลงหรือเท่าเดิม / Down)
-------------------------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd


def prepare_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
    return df


def calculate_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df['Close']
    open_p = df['Open']

    df['ROC_1D'] = close.pct_change(1) * 100
    df['ROC_3D'] = close.pct_change(3) * 100
    df['ROC_5D'] = close.pct_change(5) * 100
    df['ROC_10D'] = close.pct_change(10) * 100

    df['Intraday_Return'] = (close - open_p) / (open_p + 1e-9) * 100
    df['Overnight_Gap'] = (open_p - close.shift(1)) / (close.shift(1) + 1e-9) * 100

    df['Lag1_Return'] = df['ROC_1D'].shift(1)
    df['Lag2_Return'] = df['ROC_1D'].shift(2)
    df['Lag3_Return'] = df['ROC_1D'].shift(3)
    df['Price_Velocity'] = df['ROC_1D'] - df['ROC_3D'] / 3.0

    # RSI 14
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14, min_periods=14).mean()
    avg_loss = loss.rolling(window=14, min_periods=14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df['RSI_14'] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df['MACD_Line'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD_Line'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD_Line'] - df['MACD_Signal']

    return df


def calculate_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df['Close']

    for span in [5, 10, 20]:
        df[f'EMA_{span}'] = close.ewm(span=span, adjust=False).mean()
        df[f'Dist_EMA{span}'] = (close - df[f'EMA_{span}']) / df[f'EMA_{span}'] * 100

    df['EMA_Cross_5_20'] = (df['EMA_5'] - df['EMA_20']) / df['EMA_20'] * 100

    for w in [5, 20]:
        df[f'SMA_{w}'] = close.rolling(window=w).mean()
        df[f'Price_vs_SMA{w}'] = (close - df[f'SMA_{w}']) / df[f'SMA_{w}'] * 100

    return df


def calculate_volatility_and_candle_features(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    df = df.copy()
    close = df['Close']
    high = df['High']
    low = df['Low']
    open_p = df['Open']

    ret = close.pct_change()
    df['Volat_5D'] = ret.rolling(5).std() * np.sqrt(252) * 100
    df['Volat_20D'] = ret.rolling(20).std() * np.sqrt(252) * 100
    df['Vol_Regime_Ratio'] = df['Volat_5D'] / (df['Volat_20D'] + 1e-9)

    # Bollinger Bands 20
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    upper_band = sma20 + 2 * std20
    lower_band = sma20 - 2 * std20
    df['BB_PercentB'] = (close - lower_band) / (upper_band - lower_band + 1e-9)
    df['BB_Bandwidth'] = (upper_band - lower_band) / (sma20 + 1e-9) * 100

    # ATR 14
    hl = high - low
    hc = (high - close.shift(1)).abs()
    lc = (low - close.shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    df['ATR_14_Pct'] = (df['ATR_14'] / (close + 1e-9)) * 100

    df['Intraday_Range'] = (high - low) / (close + 1e-9) * 100
    df['Norm_Intraday_Range'] = tr / (df['ATR_14'] + 1e-9)
    df['Upper_Shadow'] = (high - np.maximum(close, open_p)) / (close + 1e-9) * 100
    df['Lower_Shadow'] = (np.minimum(close, open_p) - low) / (close + 1e-9) * 100

    return df


def calculate_volume_and_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    vol = df['Volume']

    vol_sma5 = vol.rolling(5).mean()
    vol_sma20 = vol.rolling(20).mean()
    df['Vol_Ratio_5D'] = vol / (vol_sma5 + 1e-9)
    df['Vol_Ratio_20D'] = vol / (vol_sma20 + 1e-9)

    if 'Norm_Intraday_Range' in df.columns:
        df['Market_Urgency'] = df['Norm_Intraday_Range'] * df['Vol_Ratio_5D']

    if 'Date' in df.columns:
        date_s = pd.to_datetime(df['Date'])
        df['Day_of_Week'] = date_s.dt.dayofweek
        df['Is_Monday'] = (df['Day_of_Week'] == 0).astype(int)
        df['Is_Friday'] = (df['Day_of_Week'] == 4).astype(int)
        df['Month'] = date_s.dt.month
        df['Is_Dividend_Season'] = df['Month'].isin([2, 3, 4, 8, 9]).astype(int)
        df['Is_Month_End'] = (date_s.dt.day >= 25).astype(int)
    else:
        df['Day_of_Week'] = 2
        df['Is_Monday'] = 0
        df['Is_Friday'] = 0
        df['Month'] = 6
        df['Is_Dividend_Season'] = 0
        df['Is_Month_End'] = 0

    return df


def create_next_day_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Close_Current'] = df['Close']
    df['Y_Close_Next'] = df['Close'].shift(-1)
    df['Y_Return_Next'] = (df['Y_Close_Next'] - df['Close_Current']) / (df['Close_Current'] + 1e-9)
    df['Y_Direction_Next'] = (df['Y_Close_Next'] > df['Close_Current']).astype(int)
    return df


def build_next_day_features(df: pd.DataFrame, tick_size: float = 1.00, is_inference: bool = False) -> pd.DataFrame:
    """
    Pipeline รวมการสกัด Features สำหรับ Direction Prediction
    ถ้า is_inference=False: ผูก target และ dropna รวมแถวสุดท้าย
    ถ้า is_inference=True: ไม่ผูก target และคงแถวล่าสุดไว้เพื่อ Inference
    """
    if is_inference:
        return build_next_day_inference_features(df, tick_size=tick_size)

    df = prepare_raw_dataframe(df)
    df = calculate_momentum_features(df)
    df = calculate_trend_features(df)
    df = calculate_volatility_and_candle_features(df, tick_size=tick_size)
    df = calculate_volume_and_calendar_features(df)
    df = create_next_day_targets(df)
    return df.dropna().reset_index(drop=True)


def build_next_day_inference_features(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    """
    Pipeline สกัด Features สำหรับ Inference / Paper Trading
    ไม่ตัดแถวสุดท้ายทิ้ง เพื่อให้ df.iloc[[-1]] ได้ข้อมูลวันที่ล่าสุดเสมอ
    """
    df = prepare_raw_dataframe(df)
    df = calculate_momentum_features(df)
    df = calculate_trend_features(df)
    df = calculate_volatility_and_candle_features(df, tick_size=tick_size)
    df = calculate_volume_and_calendar_features(df)
    
    feature_cols = [c for c in NEXT_DAY_DIR_FEATURES if c in df.columns]
    return df.dropna(subset=feature_cols).reset_index(drop=True)


# ชุด Candidate Features เต็มก่อนการคัดเลือก (Input ของ feature_selection/select_features.py)
NEXT_DAY_DIR_CANDIDATE_FEATURES = [
    'ROC_1D', 'ROC_3D', 'ROC_5D', 'ROC_10D',
    'Intraday_Return', 'Overnight_Gap',
    'Lag1_Return', 'Lag2_Return', 'Lag3_Return', 'Price_Velocity',
    'Dist_EMA5', 'Dist_EMA10', 'Dist_EMA20', 'EMA_Cross_5_20',
    'Price_vs_SMA5', 'Price_vs_SMA20',
    'BB_PercentB', 'BB_Bandwidth',
    'Volat_5D', 'Volat_20D', 'Vol_Regime_Ratio', 'Norm_Intraday_Range',
    'Upper_Shadow', 'Lower_Shadow',
    'RSI_14', 'MACD_Hist',
    'Vol_Ratio_5D', 'Market_Urgency',
    'Is_Monday', 'Is_Friday', 'Is_Dividend_Season', 'Is_Month_End'
]


# รายการ Features ที่คัดด้วย feature_selection/select_features.py (Backward Elimination จุด Min Validation Loss บน Fold 1 Train 2021-2023)
NEXT_DAY_DIR_ADVANC_FEATURES = [
    'Overnight_Gap',
    'Lag1_Return',
    'Lag3_Return',
    'Price_Velocity',
    'BB_Bandwidth',
    'Volat_5D',
    'Volat_20D',
    'RSI_14',
    'MACD_Hist',
    'Vol_Ratio_5D',
    'Is_Friday',
    'Is_Month_End'
]

NEXT_DAY_DIR_KBANK_FEATURES = [
    'ROC_5D',
    'Overnight_Gap',
    'Lag2_Return',
    'BB_PercentB',
    'Upper_Shadow',
    'RSI_14',
    'MACD_Hist'
]

NEXT_DAY_DIR_FEATURES = list(set(NEXT_DAY_DIR_ADVANC_FEATURES + NEXT_DAY_DIR_KBANK_FEATURES))


def get_feature_columns(ticker: str) -> list:
    """คืนค่าลิสต์ Features สำหรับ Next-Day Direction Prediction แยกรายหุ้นตามผล feature_selection/select_features.py"""
    if "ADVANC" in str(ticker).upper():
        return NEXT_DAY_DIR_ADVANC_FEATURES
    elif "KBANK" in str(ticker).upper():
        return NEXT_DAY_DIR_KBANK_FEATURES
    return NEXT_DAY_DIR_ADVANC_FEATURES


def export_feature_data_dictionary(df_features: pd.DataFrame, feature_cols: list, output_path: str):
    records = []
    for col in feature_cols:
        if col in df_features.columns:
            s = df_features[col]
            records.append({
                'Feature_Name': col,
                'Raw_Min': round(float(s.min()), 4),
                'Raw_Max': round(float(s.max()), 4),
                'Raw_Mean': round(float(s.mean()), 4),
                'Raw_Std': round(float(s.std()), 4),
                'Normalized_Scale': 'StandardScaler (Mean=0, Std=1)'
            })
    dict_df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dict_df.to_csv(output_path, index=False)
    print(f" 📋 Exported Direction Feature Data Dictionary to: {output_path}")
    return dict_df
