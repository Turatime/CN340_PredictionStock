"""
task3_next_day_evenodd/backtest/analyze_backtest_errors.py (CNN)
-------------------------------------------------------------------------
วิเคราะห์ผลบน Test ต่อเนื่อง 3 fold (2024-2026) ทีละปี
- สัดส่วนเลขคู่จริง vs ที่ CNN ทาย, Accuracy, Balanced Accuracy
- สัดส่วนราคาปิดดิบ (Close_Raw ที่ใช้ทำ label) ที่ "ตรงช่องราคา SET" (ตาราง tick ใน set_market_rules.py)
  ควรเป็น 100% ทุกปี = label คิดจากราคาที่ซื้อขายจริง (task3 เดิมใช้ราคาปรับปันผลจึงต่ำมาก)
- สัดส่วนวันที่ราคาลงท้าย .50: วันเหล่านี้ floor ให้หลักบาทเดียวกับราคาเต็มบาทด้านล่าง
ไม่มีการจำลองเทรด เพราะเลขคู่/คี่ของราคาไม่ได้บอกกำไร/ขาดทุน
-------------------------------------------------------------------------
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from set_market_rules import get_set_tick_size


def analyze_evenodd_errors_for_ticker(ticker, oos, output_dir):
    print(f"\n{'=' * 75}\n🎲 [CNN NEXT-DAY EVEN/ODD] YEARLY DIAGNOSTIC: [{ticker}]\n{'=' * 75}")
    report = oos.copy()
    report["Year"] = pd.to_datetime(report["Date"]).dt.year
    price = report["Y_Close_Raw_Next"].values
    tick = get_set_tick_size(price)
    report["On_Tick_Grid"] = np.isclose(np.round(price / tick) * tick, price, atol=1e-6).astype(int)

    rows = []
    for year, g in report.groupby("Year"):
        rows.append({"Year": int(year), "Days": len(g),
                     "Actual Even (%)": g["Actual_EvenOdd"].mean() * 100,
                     "Pred Even (%)": g["Pred_EvenOdd"].mean() * 100,
                     "Test Acc (%)": accuracy_score(g["Actual_EvenOdd"], g["Pred_EvenOdd"]) * 100,
                     "Balanced Acc (%)": balanced_accuracy_score(g["Actual_EvenOdd"], g["Pred_EvenOdd"]) * 100
                     if g["Actual_EvenOdd"].nunique() > 1 else np.nan,
                     "Raw close on SET tick grid (%)": g["On_Tick_Grid"].mean() * 100,
                     "Ends in .50 (%)": np.isclose(g["Y_Close_Raw_Next"] % 1, 0.5).mean() * 100})
    yearly = pd.DataFrame(rows)
    print(yearly.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("  ✔️ label คิดจากราคาดิบ: ควรตรงช่องราคา SET 100% ทุกปี")

    os.makedirs(output_dir, exist_ok=True)
    report.to_csv(os.path.join(output_dir, f"error_analysis_{ticker}_next_day.csv"), index=False)
    yearly.to_csv(os.path.join(output_dir, f"yearly_diagnostic_{ticker}.csv"), index=False)
    return yearly
