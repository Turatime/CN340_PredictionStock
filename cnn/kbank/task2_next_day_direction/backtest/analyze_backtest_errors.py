"""
task2_next_day_direction/backtest/analyze_backtest_errors.py (CNN)
-------------------------------------------------------------------------
วิเคราะห์ผลบน Test ต่อเนื่อง 3 fold (2024-2026) แบบเดียวกับ task2_next_day_direction/backtest เดิม
1) Diagnostic: วันที่ทายผิดเกิดในสภาพตลาดแบบไหน (ใช้อธิบายย้อนหลัง ไม่ได้ใช้ทำนาย)
2) Break-Even: Long-only ถือข้ามคืน เมื่อ P(Up) >= threshold | ต้นทุนไป-กลับ = ค่าคอม 0.336% + slippage 1 tick
-------------------------------------------------------------------------
"""

import os

import pandas as pd

from common.trading import COMMISSION_ROUNDTRIP_PCT, break_even_table

THRESHOLDS = [0.50, 0.55, 0.60, 0.65]


def classify_error_reason(row):
    r = []
    if abs(row["Actual_Return_%"]) < 0.3:
        r.append("Sideways / Flat (|Return| < 0.3%)")
    if abs(row["Actual_Return_%"]) >= 1.5:
        r.append("Strong Move (|Return| >= 1.5%)")
    if row["Weekday"] == 0:
        r.append("Monday")
    if row["Weekday"] == 4:
        r.append("Friday")
    if row["Month"] in (2, 3, 4, 8, 9):
        r.append("Dividend Season (Feb-Apr, Aug-Sep)")
    return " | ".join(r) or "Normal Day"


def analyze_direction_errors_for_ticker(ticker, oos, output_dir):
    print(f"\n{'=' * 75}\n🎯 [CNN NEXT-DAY DIRECTION] DIAGNOSTIC ERROR & BREAK-EVEN AUDIT: [{ticker}]\n{'=' * 75}")
    report = oos.copy()
    d = pd.to_datetime(report["Date"])
    report["Weekday"], report["Month"] = d.dt.weekday, d.dt.month
    report["Error_Reason"] = report.apply(classify_error_reason, axis=1)

    wrong = report[report["Correct"] == 0]
    counts = {}
    for reasons in wrong["Error_Reason"]:
        for r in reasons.split(" | "):
            counts[r] = counts.get(r, 0) + 1
    print(f"🔍 ทายผิด {len(wrong)} จาก {len(report)} วัน")
    for r, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  • {r:42s}: {c:3d} วัน")

    be, friction, slip = break_even_table(ticker, report, "Prob_Up", THRESHOLDS, "P(Up) >= {:.2f}")
    print(f"\n💰 BREAK-EVEN (Long-only, ต้นทุนไป-กลับ {friction:.3f}% = ค่าคอม {COMMISSION_ROUNDTRIP_PCT:.3f}% + slippage {slip:.3f}%)")
    print(be.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    os.makedirs(output_dir, exist_ok=True)
    report.to_csv(os.path.join(output_dir, f"error_analysis_{ticker}_next_day.csv"), index=False)
    be.to_csv(os.path.join(output_dir, f"break_even_{ticker}.csv"), index=False)
    return be
