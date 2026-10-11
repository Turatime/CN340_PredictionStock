"""
cnn/common/trading.py
-------------------------------------------------------------------------
ต้นทุนและการจำลองเทรดแบบเดียวกับโปรเจกต์เดิม (Long-only เพราะบัญชีเงินสด SET ไม่ให้ Short)
- ค่าคอม 0.157% + VAT 7% = 0.168% ต่อขา (ไป-กลับ 0.336%) เหมือน task เดิม (ไม่รวมภาษีขายหุ้น 0.11%)
- Slippage 1 tick ตามตาราง SET (set_market_rules.py ที่ root ของโปรเจกต์)
break_even_table   : แบบ task1/task2 เดิม เทรดเฉพาะวันที่ signal ผ่านเกณฑ์ คิดต้นทุนเต็มไป-กลับทุกเทรด
(Task 4 ใช้ simulate_strategy_series ของ task4_trading/run.py เดิมโดยตรง ดู cnn/kbank/task4_trading/run.py)
-------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd

from set_market_rules import average_slippage_pct

COMMISSION_ROUNDTRIP_PCT = 0.157 * 1.07 * 2
INITIAL_CAPITAL = 100_000


def break_even_table(ticker, report, signal_col, thresholds, label_fmt, require_positive=False):
    slip = average_slippage_pct(ticker, report["Date"])
    friction = COMMISSION_ROUNDTRIP_PCT + slip
    actual = report["Actual_Return_%"].values
    sig = report[signal_col].values
    rows = []
    for th in thresholds:
        mask = sig >= th
        if require_positive:
            mask &= sig > 0
        n = int(mask.sum())
        row = {"Rule": label_fmt.format(th), "Trades": n, "Skipped": len(report) - n,
               "Win Rate (%)": np.nan, "Net Return (%)": 0.0, "Net PnL (THB)": 0.0,
               "Max Drawdown (%)": 0.0, "Fees+Slippage (THB)": 0.0}
        if n:
            eq = np.cumprod(1 + (actual[mask] - friction) / 100)
            peak = np.maximum.accumulate(eq)
            row.update({"Win Rate (%)": float(np.mean(actual[mask] > 0) * 100),
                        "Net Return (%)": float((eq[-1] - 1) * 100),
                        "Net PnL (THB)": float(INITIAL_CAPITAL * (eq[-1] - 1)),
                        "Max Drawdown (%)": float(((eq - peak) / peak).min() * 100),
                        "Fees+Slippage (THB)": float(n * friction / 100 * INITIAL_CAPITAL)})
        rows.append(row)
    return pd.DataFrame(rows), friction, slip
