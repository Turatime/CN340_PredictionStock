"""
cnn/common/data.py
-------------------------------------------------------------------------
โหลดรูป (จาก cnn/build_dataset.py) + คำนวณ Target แบบ Next-Day ให้ตรงกับ task เดิม:
  Close_Current    = Close_t
  Y_Close_Next     = Close_{t+1}
  Y_Return_Next    = (Close_{t+1} - Close_t) / Close_t            (task1_next_day_price)
  Y_Direction_Next = 1 ถ้า Close_{t+1} > Close_t, ไม่งั้น 0        (task2_next_day_direction)
  Y_EvenOdd_Next   = 1 ถ้า floor(Close_Raw_{t+1}) เป็นเลขคู่        (task3_next_day_evenodd)
รูปวัน t ใช้ข้อมูลถึงวัน t เท่านั้น ส่วน target ใช้ Close วัน t+1
ทำความสะอาดก่อนใช้ (load_clean_ohlcv):
- แท่งค้าง (Volume = 0, OHLC = ราคาปิดวันก่อน) ที่ Yahoo ไม่มีข้อมูล ถูกซ่อมในไฟล์ข้อมูลแล้วด้วยราคาจริงจาก
  TradingView (data/fill_stale_bars.py) ส่วนวันหยุด SET ถูกลบออก · ตรงนี้ยังกรอง Volume = 0 ไว้กันข้อมูลใหม่ที่ยังไม่ได้ซ่อม
- Close ในไฟล์เป็นราคาปรับปันผล ใช้ทำรูปและ return ได้ แต่เลขคู่/คี่ต้องใช้ราคาดิบ Close_Raw
  (data/<TICKER>_raw_close_2021_2026.csv จาก cnn/fetch_raw_prices.py) และใช้ floor ไม่ใช่ round
  เพราะราคา KBANK ลงท้าย .50 ได้ และ np.round(x.5) ปัดไปหาเลขคู่เสมอ (124.5 -> 124, 125.5 -> 126)
-------------------------------------------------------------------------
"""

import os

import numpy as np
import pandas as pd

CNN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(CNN_DIR)
METHODS = ("candle", "stft", "cwt", "gaf")


def images_path(ticker, method):
    return os.path.join(CNN_DIR, ticker.lower(), "images", f"{ticker.upper()}_{method}.npz")


def load_images(ticker, method):
    z = np.load(images_path(ticker, method))
    return z["images"][:, None].astype(np.float32), pd.to_datetime(z["dates"])


def load_clean_ohlcv(ticker):
    """ตารางราคาที่ตัดแท่งค้าง (Volume = 0) แล้ว + คอลัมน์ราคาดิบ Close_Raw"""
    tk = ticker.upper()
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", f"{tk}_full_2021_2026.csv"), parse_dates=["Date"])
    df = df[df["Volume"] > 0].sort_values("Date").reset_index(drop=True)   # กันแท่งค้างที่ยังไม่ได้ซ่อม
    raw = pd.read_csv(os.path.join(PROJECT_ROOT, "data", f"{tk}_raw_close_2021_2026.csv"), parse_dates=["Date"],
                      usecols=["Date", "Close_Raw"])
    df = df.merge(raw, on="Date", how="left", validate="one_to_one")
    assert not df["Close_Raw"].isna().any(), f"ไม่มีราคาดิบบางวัน: รัน python3 cnn/fetch_raw_prices.py --ticker {tk}"
    return df


def load_next_day_table(ticker):
    df = load_clean_ohlcv(ticker)
    df["Close_Current"] = df["Close"]
    df["Y_Close_Next"] = df["Close"].shift(-1)
    df["Y_Close_Raw_Next"] = df["Close_Raw"].shift(-1)
    df["Y_Return_Next"] = (df["Y_Close_Next"] - df["Close_Current"]) / (df["Close_Current"] + 1e-9)
    df["Y_Direction_Next"] = (df["Y_Close_Next"] > df["Close_Current"]).astype(int)
    df["Y_EvenOdd_Next"] = (np.floor(df["Y_Close_Raw_Next"]) % 2 == 0).astype(int)
    return df


def load_task_dataset(ticker, target_col, methods=METHODS):
    """คืน (data ต่อแบบรูป, ตารางราคา/target ที่เรียงแถวตรงกับรูป)"""
    table = load_next_day_table(ticker).set_index("Date")
    data, rows = {}, None
    for m in methods:
        X, dates = load_images(ticker, m)
        tab = table.loc[dates]
        assert not tab["Y_Close_Next"].isna().any(), "มีรูปที่ไม่มีราคาวันถัดไป"
        data[m] = {"X": X, "y": tab[target_col].values.astype(np.float32), "dates": dates.values}
        rows = tab.rename_axis("Date").reset_index()
    return data, rows
