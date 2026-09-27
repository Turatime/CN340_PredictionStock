"""
task1_next_day_price/features/task_features.py
-------------------------------------------------------------------------
Feature Engineering สำหรับการทำนายราคาปิดล่วงหน้า 1 วัน (Next-Day / T+1 Ahead Close Price)
ตามข้อเสนอแนะเชิงลึกของอาจารย์ที่ปรึกษา (CN340 Machine Learning):

หลักการทางการเงิน (Financial Quant Realities):
1. ณ สิ้นวันทำการ t (16:30 น. ตลาดปิด):
   เรารู้ข้อมูลราคา OHLCV ของวัน t ครบถ้วน ได้แก่ Open, High, Low, Close, Volume
2. สิ่งที่ต้องการทำนาย (Target):
   ราคาปิดของวันทำการถัดไป (Close_{t+1})
3. วิธีการทางสถิติเพื่อป้องกัน Non-stationarity:
   เราทำนาย Next-Day Return %: Y_Return_{t+1} = (Close_{t+1} - Close_t) / Close_t
   แล้วแปลงกลับเป็นราคาปิดบาท: Pred_Close_{t+1} = Close_t * (1 + Pred_Return_{t+1})
4. ป้องกัน Data Leakage 100%:
   ไม่มีการใช้ข้อมูลของวัน t+1 มาคำนวณ Feature ของวัน t เด็ดขาด
-------------------------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd


def prepare_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """ตรวจสอบและจัดรูปแบบคอลัมน์มาตรฐาน"""
    df = df.copy()
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
    return df


def calculate_return_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณอัตราผลตอบแทนและโมเมนตัม ณ สิ้นวัน t"""
    df = df.copy()
    close = df['Close']
    open_p = df['Open']
    
    # 1-day, 3-day, 5-day, 10-day returns
    df['ROC_1D'] = close.pct_change(1) * 100
    df['ROC_3D'] = close.pct_change(3) * 100
    df['ROC_5D'] = close.pct_change(5) * 100
    df['ROC_10D'] = close.pct_change(10) * 100
    
    # Intraday & Overnight returns ของวัน t
    df['Intraday_Return'] = (close - open_p) / (open_p + 1e-9) * 100
    df['Overnight_Gap'] = (open_p - close.shift(1)) / (close.shift(1) + 1e-9) * 100
    
    # Lagged returns
    df['Lag1_Return'] = df['ROC_1D'].shift(1)
    df['Lag2_Return'] = df['ROC_1D'].shift(2)
    df['Lag3_Return'] = df['ROC_1D'].shift(3)
    
    # Price Velocity (อัตราเร่งของการเปลี่ยนแปลงราคา)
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


def calculate_trend_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณแนวโน้มและเส้นค่าเฉลี่ยเคลื่อนที่"""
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
    """คำนวณความผันผวน, Bollinger Bands, ATR และแท่งเทียน Candlestick"""
    df = df.copy()
    close = df['Close']
    high = df['High']
    low = df['Low']
    open_p = df['Open']
    
    # Historical Volatility (Annualized %)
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
    
    # Candle geometry
    df['Intraday_Range'] = (high - low) / (close + 1e-9) * 100
    df['Norm_Intraday_Range'] = tr / (df['ATR_14'] + 1e-9)
    df['Upper_Shadow'] = (high - np.maximum(close, open_p)) / (close + 1e-9) * 100
    df['Lower_Shadow'] = (np.minimum(close, open_p) - low) / (close + 1e-9) * 100
    
    return df


def calculate_volume_and_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """คำนวณปริมาณการซื้อขายและปัจจัยปฏิทิน (Calendar Seasonality)"""
    df = df.copy()
    vol = df['Volume']
    
    # Volume Ratios
    vol_sma5 = vol.rolling(5).mean()
    vol_sma20 = vol.rolling(20).mean()
    df['Vol_Ratio_5D'] = vol / (vol_sma5 + 1e-9)
    df['Vol_Ratio_20D'] = vol / (vol_sma20 + 1e-9)
    
    # Market Urgency (Optiver Interaction)
    if 'Norm_Intraday_Range' in df.columns:
        df['Market_Urgency'] = df['Norm_Intraday_Range'] * df['Vol_Ratio_5D']
        
    # Calendar Anomalies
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
    """
    สร้าง Target สำหรับการทำนายข้าม 1 วัน (Next-Day Close Price: Close_{t+1}):
    - Close_Current: ราคาปิดของวัน t (ฐานอ้างอิง)
    - Y_Close_Next: ราคาปิดของวัน t+1 (คำตอบที่ต้องการทาย)
    - Y_Return_Next: อัตราผลตอบแทนวันถัดไป (Target สำหรับ Regression)
    - Y_Direction_Next: ทิศทางวันถัดไป (1 = ขึ้น, 0 = ลงหรือเท่าเดิม)
    """
    df = df.copy()
    df['Close_Current'] = df['Close']
    df['Y_Close_Next'] = df['Close'].shift(-1)
    
    # Return Target (Stationary Formulation)
    df['Y_Return_Next'] = (df['Y_Close_Next'] - df['Close_Current']) / (df['Close_Current'] + 1e-9)
    
    # Direction Target
    df['Y_Direction_Next'] = (df['Y_Close_Next'] > df['Close_Current']).astype(int)
    
    return df


def build_next_day_features(df: pd.DataFrame, tick_size: float = 1.00, is_inference: bool = False) -> pd.DataFrame:
    """
    Pipeline รวมการสกัด Features ทั้งหมดสำหรับโมเดลทำนายข้าม 1 วัน
    ตัดค่า NaN จากช่วง Rolling 20 วันแรกออก
    ถ้า is_inference=False: สร้าง targets และตัดแถวสุดท้าย (เพราะยังไม่รู้ราคาพรุ่งนี้)
    ถ้า is_inference=True: ไม่สร้าง target และไม่ตัดแถวสุดท้าย เพื่อนำแถวล่าสุดไป Inference
    """
    if is_inference:
        return build_next_day_inference_features(df, tick_size=tick_size)

    df = prepare_raw_dataframe(df)
    df = calculate_return_momentum_features(df)
    df = calculate_trend_moving_averages(df)
    df = calculate_volatility_and_candle_features(df, tick_size=tick_size)
    df = calculate_volume_and_calendar_features(df)
    df = create_next_day_targets(df)
    
    # ตัดแถวที่ติด NaN จากช่วง Warm-up 20 วันแรก และแถวสุดท้ายที่ไม่มีวันถัดไป
    df_clean = df.dropna().reset_index(drop=True)
    return df_clean


def build_next_day_inference_features(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    """
    Pipeline สกัด Features สำหรับ Inference / Paper Trading / Live Prediction
    ไม่ผูก Targets และไม่ตัดแถวสุดท้ายทิ้ง ทำให้ df.iloc[[-1]] ได้ข้อมูลของแท่งวันล่าสุดจริง
    """
    df = prepare_raw_dataframe(df)
    df = calculate_return_momentum_features(df)
    df = calculate_trend_moving_averages(df)
    df = calculate_volatility_and_candle_features(df, tick_size=tick_size)
    df = calculate_volume_and_calendar_features(df)
    
    feature_cols = [c for c in NEXT_DAY_FEATURES if c in df.columns]
    df_clean = df.dropna(subset=feature_cols).reset_index(drop=True)
    return df_clean


# ชุด Candidate Features เต็มก่อนการคัดเลือก (Input ของ feature_selection/select_features.py)
NEXT_DAY_CANDIDATE_FEATURES = [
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
NEXT_DAY_ADVANC_FEATURES = [
    'Overnight_Gap',
    'Lag1_Return',
    'Upper_Shadow',
    'MACD_Hist',
    'Vol_Ratio_5D',
    'Is_Dividend_Season',
    'Is_Month_End'
]

NEXT_DAY_KBANK_FEATURES = [
    'Overnight_Gap',
    'Price_Velocity'
]

NEXT_DAY_FEATURES = list(set(NEXT_DAY_ADVANC_FEATURES + NEXT_DAY_KBANK_FEATURES))


def get_feature_columns(ticker: str) -> list:
    """คืนค่าลิสต์ Features สำหรับ Next-Day Price Prediction แยกรายหุ้นตามผล feature_selection/select_features.py"""
    if "ADVANC" in str(ticker).upper():
        return NEXT_DAY_ADVANC_FEATURES
    elif "KBANK" in str(ticker).upper():
        return NEXT_DAY_KBANK_FEATURES
    return NEXT_DAY_ADVANC_FEATURES


def export_feature_data_dictionary(df_features: pd.DataFrame, feature_cols: list, output_path: str):
    """
    สร้างและบันทึกตาราง Data Dictionary & Feature Range (Min-Max-Mean-Std)
    ตอบคำถามอาจารย์ในเทปเรื่อง Range ของแต่ละแกน และการ Normalization
    """
    records = []
    
    descriptions = {
        'ROC_1D': '1-Day Close-to-Close Return %',
        'ROC_3D': '3-Day Close-to-Close Return %',
        'ROC_5D': '5-Day Close-to-Close Return %',
        'ROC_10D': '10-Day Close-to-Close Return %',
        'Intraday_Return': 'Intraday Close vs Open Return %',
        'Overnight_Gap': 'Overnight Open vs Prev Close Gap %',
        'Lag1_Return': 'Lag-1 Day Return %',
        'Lag2_Return': 'Lag-2 Day Return %',
        'Lag3_Return': 'Lag-3 Day Return %',
        'Price_Velocity': 'Return Acceleration (ROC_1D - ROC_3D/3)',
        'Dist_EMA5': 'Distance to 5-Day EMA %',
        'Dist_EMA10': 'Distance to 10-Day EMA %',
        'Dist_EMA20': 'Distance to 20-Day EMA %',
        'EMA_Cross_5_20': 'EMA 5/20 Golden Cross Spread %',
        'Price_vs_SMA5': 'Distance to 5-Day SMA %',
        'Price_vs_SMA20': 'Distance to 20-Day SMA %',
        'BB_PercentB': 'Bollinger Band %B Position [0, 1]',
        'BB_Bandwidth': 'Bollinger Band Bandwidth %',
        'Volat_5D': '5-Day Annualized Historical Volatility %',
        'Volat_20D': '20-Day Annualized Historical Volatility %',
        'Vol_Regime_Ratio': 'Volatility Regime Shift (Volat_5D / Volat_20D)',
        'Norm_Intraday_Range': 'Normalized Intraday Range (True Range / ATR14)',
        'Upper_Shadow': 'Upper Candlestick Shadow %',
        'Lower_Shadow': 'Lower Candlestick Shadow %',
        'RSI_14': 'Relative Strength Index 14 Days [0, 100]',
        'MACD_Hist': 'MACD Histogram (Momentum Shift)',
        'Vol_Ratio_5D': 'Volume vs 5-Day Average Volume Ratio',
        'Market_Urgency': 'Optiver Auction/Market Urgency Index',
        'Is_Monday': 'Monday Sentiment Reset Binary Flag [0, 1]',
        'Is_Friday': 'Friday Weekend Risk-Off Binary Flag [0, 1]',
        'Is_Dividend_Season': 'SET Dividend XD Season (Feb-Apr, Aug-Sep) [0, 1]',
        'Is_Month_End': 'Institutional Window Dressing (Date >= 25) [0, 1]'
    }
    
    for col in feature_cols:
        if col in df_features.columns:
            s = df_features[col]
            records.append({
                'Feature_Name': col,
                'Description': descriptions.get(col, 'Technical Indicator'),
                'Raw_Min': round(float(s.min()), 4),
                'Raw_Max': round(float(s.max()), 4),
                'Raw_Mean': round(float(s.mean()), 4),
                'Raw_Std': round(float(s.std()), 4),
                'Normalized_Scale': 'StandardScaler (Mean=0, Std=1)'
            })
            
    dict_df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dict_df.to_csv(output_path, index=False)
    print(f" 📋 Exported Feature Data Dictionary & Range Table to: {output_path}")
    return dict_df
