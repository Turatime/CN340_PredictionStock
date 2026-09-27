"""
set_market_rules.py
-------------------------------------------------------------------------
กฎตลาดหลักทรัพย์แห่งประเทศไทย (SET) ที่ใช้ร่วมกันในการจำลองต้นทุนการเทรด
- ตาราง Tick Size ตามช่วงราคา
- Slippage เฉลี่ย 1 Tick คำนวณจากราคาปิดจริงรายวันในช่วงทดสอบ
-------------------------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# (ราคาต่ำกว่า, Tick Size) ตามตาราง SET
SET_TICK_TABLE = [
    (2.0, 0.01),
    (5.0, 0.02),
    (10.0, 0.05),
    (25.0, 0.10),
    (100.0, 0.25),
    (200.0, 0.50),
    (400.0, 1.00),
]
SET_TICK_ABOVE_400 = 2.00


def get_set_tick_size(prices):
    """คืนค่า Tick Size ตามตาราง SET สำหรับราคาเดียวหรือ array ของราคา"""
    prices = np.asarray(prices, dtype=float)
    ticks = np.full(prices.shape, SET_TICK_ABOVE_400)
    for upper, tick in reversed(SET_TICK_TABLE):
        ticks = np.where(prices < upper, tick, ticks)
    return ticks


def average_slippage_pct(ticker: str, dates) -> float:
    """Slippage เฉลี่ย 1 Tick (% ของราคา) จากราคาปิดจริงในวันที่ระบุ"""
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", f"{ticker}_full_2021_2026.csv"), usecols=["Date", "Close"])
    df["Date"] = pd.to_datetime(df["Date"])
    closes = df.set_index("Date")["Close"].reindex(pd.to_datetime(pd.Series(dates))).dropna().values
    return float(np.mean(get_set_tick_size(closes) / closes) * 100.0)
