"""
task3_next_day_evenodd/features/task_features.py
-------------------------------------------------------------------------
Feature Engineering สำหรับการทำนายเลขคู่/คี่ของราคาปิดล่วงหน้า 1 วัน (Next-Day Even/Odd Parity)
ณ สิ้นวันทำการ t (16:30 น.) ทำนายว่าราคาปิดของวันทำการถัดไป (Close_{t+1})
จะเป็นเลขคู่ (1 = Even) หรือเลขคี่ (0 = Odd)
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


def calculate_parity_and_microstructure_features(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    df = df.copy()
    close = df['Close']
    open_p = df['Open']
    high = df['High']
    low = df['Low']
    vol = df['Volume']

    # 1. Parity History (ประวัติเลขคู่คี่ในอดีต)
    df['Current_EvenOdd'] = (np.round(close) % 2 == 0).astype(int)
    df['Lag1_EvenOdd'] = df['Current_EvenOdd'].shift(1)
    df['Lag2_EvenOdd'] = df['Current_EvenOdd'].shift(2)
    df['Lag3_EvenOdd'] = df['Current_EvenOdd'].shift(3)
    df['Rolling_Even_Ratio_5D'] = df['Current_EvenOdd'].rolling(5).mean()
    df['Rolling_Even_Ratio_20D'] = df['Current_EvenOdd'].rolling(20).mean()

    # 2. Tick & Decimal Microstructure
    df['Price_Fractional'] = close - np.floor(close)
    df['Tick_Spread'] = (close / tick_size) % 2

    # 3. Volatility & Range
    hl = high - low
    hc = (high - close.shift(1)).abs()
    lc = (low - close.shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    df['ATR_14_Pct'] = (df['ATR_14'] / (close + 1e-9)) * 100
    df['Norm_Intraday_Range'] = tr / (df['ATR_14'] + 1e-9)

    ret = close.pct_change()
    df['Volat_5D'] = ret.rolling(5).std() * np.sqrt(252) * 100
    df['Volat_20D'] = ret.rolling(20).std() * np.sqrt(252) * 100

    # 4. Momentum & Shadows
    df['ROC_1D'] = close.pct_change(1) * 100
    df['Intraday_Return'] = (close - open_p) / (open_p + 1e-9) * 100
    df['Upper_Shadow'] = (high - np.maximum(close, open_p)) / (close + 1e-9) * 100
    df['Lower_Shadow'] = (np.minimum(close, open_p) - low) / (close + 1e-9) * 100

    # 5. Volume
    vol_sma5 = vol.rolling(5).mean()
    df['Vol_Ratio_5D'] = vol / (vol_sma5 + 1e-9)

    # 6. Calendar Anomalies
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


def create_next_day_evenodd_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Close_Current'] = df['Close']
    df['Y_Close_Next'] = df['Close'].shift(-1)
    # Target: ราคาปิดวันพรุ่งนี้เป็นคู่ (1) หรือคี่ (0)
    df['Y_EvenOdd_Next'] = (np.round(df['Y_Close_Next']) % 2 == 0).astype(int)
    return df


def build_next_day_features(df: pd.DataFrame, tick_size: float = 1.00, is_inference: bool = False) -> pd.DataFrame:
    """
    Pipeline รวมการสกัด Features สำหรับ Even/Odd Parity Prediction
    ถ้า is_inference=False: ผูก target และ dropna รวมแถวสุดท้าย
    ถ้า is_inference=True: ไม่ผูก target และคงแถวล่าสุดไว้เพื่อ Inference
    """
    if is_inference:
        return build_next_day_inference_features(df, tick_size=tick_size)

    df = prepare_raw_dataframe(df)
    df = calculate_parity_and_microstructure_features(df, tick_size=tick_size)
    df = create_next_day_evenodd_targets(df)
    return df.dropna().reset_index(drop=True)


def build_next_day_inference_features(df: pd.DataFrame, tick_size: float = 1.00) -> pd.DataFrame:
    """
    Pipeline สกัด Features สำหรับ Even/Odd Inference
    ไม่ตัดแถวสุดท้ายทิ้ง เพื่อให้ df.iloc[[-1]] ได้ข้อมูลวันที่ล่าสุดเสมอ
    """
    df = prepare_raw_dataframe(df)
    df = calculate_parity_and_microstructure_features(df, tick_size=tick_size)
    
    feature_cols = [c for c in NEXT_DAY_EO_FEATURES if c in df.columns]
    return df.dropna(subset=feature_cols).reset_index(drop=True)


# ชุด Candidate Features เต็มก่อนการคัดเลือก (Input ของ feature_selection/select_features.py)
NEXT_DAY_EO_CANDIDATE_FEATURES = [
    'Current_EvenOdd', 'Lag1_EvenOdd', 'Lag2_EvenOdd', 'Lag3_EvenOdd',
    'Rolling_Even_Ratio_5D', 'Rolling_Even_Ratio_20D',
    'Price_Fractional', 'Tick_Spread',
    'Norm_Intraday_Range', 'Volat_5D', 'Volat_20D',
    'ROC_1D', 'Intraday_Return',
    'Upper_Shadow', 'Lower_Shadow', 'Vol_Ratio_5D',
    'Day_of_Week', 'Is_Monday', 'Is_Friday', 'Is_Dividend_Season', 'Is_Month_End'
]


# รายการ Features ที่คัดด้วย feature_selection/select_features.py (Backward Elimination จุด Min Validation Loss บน Fold 1 Train 2021-2023)
NEXT_DAY_EO_ADVANC_FEATURES = [
    'Lag1_EvenOdd',
    'Lag2_EvenOdd',
    'Lag3_EvenOdd',
    'Rolling_Even_Ratio_5D',
    'Lower_Shadow'
]

NEXT_DAY_EO_KBANK_FEATURES = [
    'Price_Fractional',
    'Tick_Spread',
    'Lower_Shadow',
    'Vol_Ratio_5D',
    'Day_of_Week',
    'Is_Friday',
    'Is_Month_End'
]

NEXT_DAY_EO_FEATURES = list(set(NEXT_DAY_EO_ADVANC_FEATURES + NEXT_DAY_EO_KBANK_FEATURES))


def get_feature_columns(ticker: str) -> list:
    """คืนค่าลิสต์ Features สำหรับ Next-Day EvenOdd Prediction แยกรายหุ้นตามผล feature_selection/select_features.py"""
    if "ADVANC" in str(ticker).upper():
        return NEXT_DAY_EO_ADVANC_FEATURES
    elif "KBANK" in str(ticker).upper():
        return NEXT_DAY_EO_KBANK_FEATURES
    return NEXT_DAY_EO_ADVANC_FEATURES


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
    print(f" 📋 Exported Even/Odd Feature Data Dictionary to: {output_path}")
    return dict_df
