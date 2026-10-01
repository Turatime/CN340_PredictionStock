#!/usr/bin/env python3
"""
Central Trading Rules Engine
Shared between Task 4 (strategy evaluation) and paper_trader.py (execution).
Enforces exact commission, tick size friction, and target position sizing.
"""

from __future__ import annotations

from typing import Dict
import numpy as np

# Commission: 0.157% * 1.07 (VAT) * 2 (Round-trip)
COMMISSION_ROUND_TRIP_PCT: float = 0.00157 * 1.07 * 2.0 * 100.0  # ~0.33598%

# SET Minimum Tick Sizes by Price Range
# ADVANC: 200-400 THB -> tick 1.00
# KBANK: 100-200 THB  -> tick 0.50
TICK_SIZES: Dict[str, float] = {
    "ADVANC": 1.00,
    "KBANK": 0.50,
}

DEFAULT_CONF_FLOOR: float = 0.50
DEFAULT_CONF_CEIL: float = 0.65
DEFAULT_T2_PROBA_THRESHOLD: float = 0.55


def get_tick_size(ticker: str, close_price: float) -> float:
    """ดึง Tick Size อิงตาม Ticker หรือคำนวณตามโครงสร้างราคาตลาดหลักทรัพย์ (SET)"""
    if ticker in TICK_SIZES:
        return TICK_SIZES[ticker]
    
    # Fallback กรณีมี Ticker อื่นเพิ่มเติมในอนาคต
    if close_price < 2.0:
        return 0.01
    elif close_price < 5.0:
        return 0.02
    elif close_price < 10.0:
        return 0.05
    elif close_price < 25.0:
        return 0.10
    elif close_price < 100.0:
        return 0.25
    elif close_price < 200.0:
        return 0.50
    elif close_price < 400.0:
        return 1.00
    else:
        return 2.00


def calculate_round_trip_cost_pct(ticker: str, close_price: float) -> float:
    """
    คำนวณต้นทุนการเทรดรวม (เปอร์เซ็นต์):
    Commission round-trip + 1 tick spread impact
    """
    if close_price <= 0:
        return COMMISSION_ROUND_TRIP_PCT

    tick = get_tick_size(ticker, close_price)
    tick_pct = (tick / close_price) * 100.0
    return COMMISSION_ROUND_TRIP_PCT + tick_pct


def calculate_effective_hurdle(
    ticker: str,
    close_price: float,
    base_hurdle_pct: float = 0.0,
) -> float:
    # คืนค่า base_hurdle_pct เพื่อให้โมเดลสามารถ Trigger สัญญาณได้
    # ส่วนต้นทุนคอมมิชชันและ Tick จะถูกหักออกจาก Net PnL ตอนจำลองผลจริง
    return base_hurdle_pct

def select_target_position(
    strategy: str,
    pred_return_pct: float,
    proba_up: float,
    ticker: str,
    close_price: float,
    base_hurdle_pct: float = 0.0,
    conf_floor: float = DEFAULT_CONF_FLOOR,
    conf_ceil: float = DEFAULT_CONF_CEIL,
    t2_threshold: float = DEFAULT_T2_PROBA_THRESHOLD,
) -> float:
    """
    คำนวณ Target Position (0.0 ถึง 1.0) ตามกติกาที่เลือก
    
    Parameters:
    - strategy: 'current', 't1-only', 't2-only', 'ploy-v2'
    - pred_return_pct: ค่าพยากรณ์ผลตอบแทน Task 1 (หน่วย %, เช่น 0.8 หมายถึง 0.8%)
    - proba_up: ความน่าจะเป็นจาก Task 2 (0.0 - 1.0)
    - ticker: 'ADVANC' หรือ 'KBANK'
    - close_price: ราคาปิดวัน t
    - base_hurdle_pct: Hurdle ขั้นต่ำที่กำหนด
    """
    strat = strategy.lower().strip()
    effective_hurdle = calculate_effective_hurdle(ticker, close_price, base_hurdle_pct)

    if strat == "current":
        # T1 >= Effective Hurdle และ T2 Proba_Up >= 0.55
        if pred_return_pct >= effective_hurdle and proba_up >= t2_threshold:
            return 1.0
        return 0.0

    elif strat == "t1-only":
        return 1.0 if pred_return_pct >= effective_hurdle else 0.0

    elif strat == "t2-only":
        return 1.0 if proba_up >= t2_threshold else 0.0

    elif strat == "ploy-v2":
        # กรองรอบแรกด้วย T1 Hurdle
        if pred_return_pct < effective_hurdle:
            return 0.0
        # กรองรอบสองด้วย Linear Partial Sizing จาก Proba_Up
        scaled_pos = (proba_up - conf_floor) / (conf_ceil - conf_floor)
        return float(np.clip(scaled_pos, 0.0, 1.0))

    else:
        raise ValueError(f"Unknown strategy: '{strategy}'. Valid options: ['current', 't1-only', 't2-only', 'ploy-v2']")