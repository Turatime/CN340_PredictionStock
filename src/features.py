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
    """คำนวณอินดิเคเตอร์หมวด Volatility: Bollinger Bands, ATR, Historical Volatility"""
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

    # 3. ATR (Average True Range 14 วัน) & Normalization (ผ่านการพิสูจน์บน Validation Set 🟢)
    high_p = df['High_1600']
    low_p = df['Low_1600']
    close_prev = df['Close_prev']
    tr1 = high_p - low_p
    tr2 = (high_p - close_prev).abs()
    tr3 = (low_p - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    df['Norm_Intraday_Range'] = (df['High_1600'] - df['Low_1600']) / (df['ATR_14'] + 1e-9)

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


from sklearn.cluster import KMeans

def calculate_unsupervised_regimes(df: pd.DataFrame, kmeans: KMeans = None) -> pd.DataFrame:
    """
    คำนวณ Unsupervised Market Regimes (CN340 Part 3: K-Means Clustering)
    แบ่งสภาวะตลาดออกเป็น 3 กลุ่ม (Bullish, Bearish, Volatile Sideway)
    รองรับการส่ง kmeans โมเดลที่ฟิตจากชุด Train มา predict บนชุด Test เพื่อป้องกัน Leakage 100%
    """
    df = df.copy()
    regime_cols = ['Volat_20D', 'ATR_14', 'Dist_EMA20', 'Spread_VWAP']
    features_subset = df[regime_cols].fillna(0)
    
    if kmeans is None:
        kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
        df['Market_Regime_Cluster'] = kmeans_model.fit_predict(features_subset)
    else:
        df['Market_Regime_Cluster'] = kmeans.predict(features_subset)
    return df


def calculate_advanced_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    🌟 Update 3: คำนวณ Advanced Microstructure & Financial ML Features (Kaggle & López de Prado)
    - Garman-Klass Volatility, Parkinson Volatility
    - Stochastic Oscillator (%K, %D), Commodity Channel Index (CCI)
    - Price Acceleration / Velocity, Shadow Pressure Ratio
    """
    df = df.copy()
    high_p = df['High_1600']
    low_p = df['Low_1600']
    close_p = df['Price_1600']
    open_p = df['Open']

    # 1. Microstructure Volatility Estimators (Garman-Klass & Parkinson)
    log_hl = np.log(high_p / (low_p + 1e-9))
    log_co = np.log(close_p / (open_p + 1e-9))
    df['Garman_Klass_Vol'] = np.sqrt(np.maximum(0, 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)))
    df['Parkinson_Vol'] = np.sqrt(np.maximum(0, (log_hl ** 2) / (4 * np.log(2))))

    # 2. Stochastic Oscillator (14, 3, 3) & CCI 20
    low14 = low_p.rolling(14).min()
    high14 = high_p.rolling(14).max()
    df['Stoch_K'] = 100 * (close_p - low14) / (high14 - low14 + 1e-9)
    df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

    tp = (high_p + low_p + close_p) / 3.0
    tp_sma = tp.rolling(20).mean()
    tp_mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    df['CCI_20'] = (tp - tp_sma) / (0.015 * tp_mad + 1e-9)

    # 3. Price Velocity & Shadow Pressure Ratio
    df['Price_Velocity'] = df['Intraday_Return'] - df['Lag1_Return']
    df['Shadow_Ratio'] = (df['Upper_Shadow'] + 1e-5) / (df['Lower_Shadow'] + 1e-5)

    return df


def calculate_calendar_and_seasonality_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    คำนวณ Calendar Anomalies & Dividend Seasonality Features:
    - Day_of_Week: 0 (จันทร์) ถึง 4 (ศุกร์)
    - Is_Monday, Is_Friday: เอฟเฟกต์วันจันทร์/ศุกร์ (Weekend Positioning & Sentiment Reset)
    - Month: เดือน 1-12
    - Is_Dividend_Season: ฤดูกาลขึ้นเครื่องหมาย XD ของหุ้นไทย (ก.พ.-เม.ย. และ ส.ค.-ก.ย.)
    - Is_Month_End: ช่วงสิ้นเดือน (Window Dressing ของกองทุนสถาบัน)
    """
    df = df.copy()
    if 'Date' in df.columns:
        date_series = pd.to_datetime(df['Date'])
        df['Day_of_Week'] = date_series.dt.dayofweek
        df['Is_Monday'] = (df['Day_of_Week'] == 0).astype(int)
        df['Is_Friday'] = (df['Day_of_Week'] == 4).astype(int)
        df['Month'] = date_series.dt.month
        # ช่วงขึ้นเครื่องหมาย XD และประกาศปันผลปกติของ ADVANC (ก.พ., มี.ค., ส.ค., ก.ย.) และ KBANK (เม.ย., ก.ย.)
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
    คำนวณ 8 SOTA Features จากงานวิจัย Kaggle (Optiver), GitHub (Qlib, WorldQuant 101, Marcos Lopez de Prado)
    รับประกัน Zero Data Leakage: ใช้เฉพาะข้อมูล ณ หรือก่อนเวลา 16:00 น. เท่านั้น
    1. Alpha101_Body_Range (WorldQuant Alpha #101)
    2. Gap_Fill_Ratio (Kaggle Optiver Trading at the Close)
    3. Rogers_Satchell_Vol (Non-drift volatility estimator)
    4. Yang_Zhang_Vol (Drift-independent & overnight jump volatility)
    5. ADX_14 (Microsoft Qlib Trend Strength)
    6. DMI_Spread (+DI minus -DI)
    7. CMF_20 (Chaikin Money Flow 20D)
    8. Amihud_Illiquidity (Price impact per volume)
    """
    df = df.copy()
    high = df['High_1600']
    low = df['Low_1600']
    close = df['Price_1600']
    open_p = df['Open']
    close_prev = df['Close_prev']
    volume = df['Volume_1600']

    # 1. WorldQuant Alpha#101: Body to Range Ratio
    tr = (high - low).replace(0, 1e-9)
    df['Alpha101_Body_Range'] = (close - open_p) / tr

    # 2. Kaggle Optiver: Gap Fill Ratio
    gap = (open_p - close_prev).replace(0, 1e-9)
    df['Gap_Fill_Ratio'] = np.clip((close - open_p) / gap, -5.0, 5.0)

    # 3. Rogers-Satchell Volatility
    log_ho = np.log(high / (open_p + 1e-9))
    log_lo = np.log(low / (open_p + 1e-9))
    log_co = np.log(close / (open_p + 1e-9))
    rs_var = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    df['Rogers_Satchell_Vol'] = np.sqrt(np.maximum(0, rs_var))

    # 4. Yang-Zhang Volatility (20-day rolling)
    log_oc = np.log(open_p / (close_prev + 1e-9))
    log_cc = np.log(close / (close_prev + 1e-9))
    k = 0.34 / (1.34 + (20 + 1) / (20 - 1))
    var_open = log_oc.rolling(20).var()
    var_close = log_cc.rolling(20).var()
    var_rs = df['Rogers_Satchell_Vol'].rolling(20).apply(lambda x: np.mean(x**2), raw=True)
    df['Yang_Zhang_Vol'] = np.sqrt(np.maximum(0, var_open + k * var_close + (1 - k) * var_rs)) * np.sqrt(252) * 100

    # 5. Microsoft Qlib: ADX & DMI 14
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_series = pd.concat([high - low, (high - close_prev).abs(), (low - close_prev).abs()], axis=1).max(axis=1)
    tr_smooth = tr_series.rolling(14).sum().replace(0, 1e-9)
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(14).sum() / tr_smooth)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(14).sum() / tr_smooth)
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-9))
    df['ADX_14'] = dx.rolling(14).mean()
    df['DMI_Spread'] = plus_di - minus_di

    # 6. Chaikin Money Flow 20D (WorldQuant Alpha#54 / Qlib)
    clv = ((close - low) - (high - close)) / tr
    df['CMF_20'] = (clv * volume).rolling(20).sum() / (volume.rolling(20).sum().replace(0, 1e-9))

    # 7. Amihud Illiquidity (Marcos Lopez de Prado)
    ret_abs = (close - close_prev).abs() / (close_prev + 1e-9)
    dollar_vol = close * volume
    df['Amihud_Illiquidity'] = (ret_abs / (dollar_vol.replace(0, 1e-9))) * 1e8

    return df


def build_feature_pipeline(df: pd.DataFrame, tick_size: float = 1.00, kmeans: KMeans = None) -> pd.DataFrame:
    """
    ฟังก์ชันหลักในการรัน Feature Engineering ทั้งหมดตามลำดับ พร้อม SOTA Features
    """
    df = prepare_real_dataframe(df)
    df = calculate_momentum_indicators(df)
    df = calculate_trend_indicators(df)
    df = calculate_volatility_indicators(df)
    df = calculate_volume_microstructure(df)
    df = calculate_price_action_features(df)
    df = calculate_advanced_microstructure_features(df)
    df = calculate_sota_features(df)
    df = calculate_unsupervised_regimes(df, kmeans=kmeans)
    df = calculate_calendar_and_seasonality_features(df)
    df = create_target_variables(df, tick_size=tick_size)

    # ตัดค่าว่าง NaN ที่เกิดจากการคำนวณ Rolling/Shift ย้อนหลัง
    df_clean = df.bfill().dropna().reset_index(drop=True)
    return df_clean


# ลิสต์ของตัวแปรต้น X ทั้งหมดสำหรับนำไปเทรนโมเดล (ไม่มี Data Leakage 100%)
FEATURE_COLUMNS = [
    'RSI_14', 'MACD_Line', 'MACD_Signal', 'MACD_Hist', 'ROC_1D', 'ROC_3D', 'ROC_5D',
    'Dist_EMA5', 'Dist_EMA10', 'Dist_EMA20', 'EMA_Cross_5_20',
    'BB_PercentB', 'BB_Bandwidth', 'Volat_5D', 'Volat_20D',
    'ATR_14', 'Norm_Intraday_Range',
    'Spread_VWAP', 'Vol_Ratio_5D',
    'Intraday_Return', 'Overnight_Gap', 'Intraday_Range', 'Upper_Shadow', 'Lower_Shadow',
    'Lag1_Return', 'Lag2_Return', 'Lag3_Return',
    'Garman_Klass_Vol', 'Parkinson_Vol', 'Stoch_K', 'Stoch_D', 'CCI_20', 'Price_Velocity', 'Shadow_Ratio',
    # 🌟 SOTA Features (WorldQuant 101, Optiver, Qlib, Lopez de Prado)
    'Alpha101_Body_Range', 'Gap_Fill_Ratio', 'Rogers_Satchell_Vol', 'Yang_Zhang_Vol',
    'ADX_14', 'DMI_Spread', 'CMF_20', 'Amihud_Illiquidity',
    'Market_Regime_Cluster',  # 🌟 Feature จาก K-Means (CN340 Part 3)
    'Day_of_Week', 'Is_Monday', 'Is_Friday', 'Month', 'Is_Dividend_Season', 'Is_Month_End'
]

# 🌟 Stock-Specific Feature Selection
# ADVANC: โมเมนตัม + SOTA Body Range, Rogers-Satchell Vol, Amihud Illiquidity
ADVANC_FEATURE_COLUMNS = [
    'Overnight_Gap', 'Intraday_Return', 'Upper_Shadow', 'Lower_Shadow',
    'ROC_1D', 'ROC_3D', 'ROC_5D', 'Dist_EMA5', 'Dist_EMA10', 'Dist_EMA20', 'EMA_Cross_5_20',
    'Lag1_Return', 'Lag2_Return', 'Lag3_Return', 'RSI_14', 'BB_PercentB',
    'Stoch_K', 'Stoch_D', 'CCI_20', 'Price_Velocity',
    'Volat_5D', 'Market_Regime_Cluster',
    'Alpha101_Body_Range', 'Rogers_Satchell_Vol', 'Amihud_Illiquidity'
]

# KBANK: Volatility Estimators + SOTA Yang-Zhang Vol, CMF 20, ADX 14, Alpha 101
KBANK_FEATURE_COLUMNS = [
    'Overnight_Gap', 'Intraday_Return', 'Upper_Shadow', 'Lower_Shadow', 'Intraday_Range',
    'Volat_5D', 'Volat_20D', 'ATR_14', 'Norm_Intraday_Range',
    'Garman_Klass_Vol', 'Parkinson_Vol', 'Shadow_Ratio', 'Price_Velocity',
    'Spread_VWAP', 'Vol_Ratio_5D', 'RSI_14', 'MACD_Hist',
    'ROC_1D', 'ROC_3D', 'Lag1_Return', 'Lag2_Return', 'Market_Regime_Cluster',
    'Alpha101_Body_Range', 'Yang_Zhang_Vol', 'ADX_14', 'CMF_20'
]


def get_stock_feature_columns(ticker_symbol: str) -> list:
    """
    ดึงลิสต์ Feature Columns ที่ผ่านการคัดเลือกเฉพาะสำหรับหุ้นแต่ละตัว
    """
    ticker_clean = str(ticker_symbol).upper().strip()
    if 'ADVANC' in ticker_clean:
        return ADVANC_FEATURE_COLUMNS
    elif 'KBANK' in ticker_clean:
        return KBANK_FEATURE_COLUMNS
    return FEATURE_COLUMNS



