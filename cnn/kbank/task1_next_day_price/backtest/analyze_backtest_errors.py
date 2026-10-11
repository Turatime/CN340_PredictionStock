"""
task1_next_day_price/backtest/analyze_backtest_errors.py (CNN)
-------------------------------------------------------------------------
วิเคราะห์ผลบน Test ต่อเนื่อง 3 fold (2024-2026) แบบเดียวกับ task1_next_day_price/backtest เดิม
1) Diagnostic: จัดกลุ่มวันที่ error สูงตามสภาพตลาด (ใช้อธิบายย้อนหลัง ไม่ได้ใช้ทำนาย)
2) Break-Even: จำลอง Long-only (บัญชีเงินสด SET ไม่ให้ Short) ถือข้ามคืน Close_t -> Close_{t+1}
   ซื้อเมื่อ CNN ทำนาย return >= hurdle | ต้นทุนต่อเทรด = ค่าคอม 0.157%+VAT ไป-กลับ 0.336%
   + slippage 1 tick ตามตาราง SET (set_market_rules.average_slippage_pct)
-------------------------------------------------------------------------
"""

import os

import pandas as pd

from common.trading import COMMISSION_ROUNDTRIP_PCT, break_even_table

HURDLES = [0.0, 0.3, 0.5, 0.7, 1.0]


def classify_error_reason(row):
    r = []
    if abs(row["Actual_Return_%"]) >= 1.5:
        r.append("Strong Trend Day (|Return| >= 1.5%)")
    if abs(row["Actual_Return_%"]) < 0.3:
        r.append("Sideways Noise (|Return| < 0.3%)")
    if row["Weekday"] == 0:
        r.append("Monday")
    if row["Weekday"] == 4:
        r.append("Friday")
    if row["Month"] in (2, 3, 4, 8, 9):
        r.append("Dividend Season (Feb-Apr, Aug-Sep)")
    return " | ".join(r) or "Normal Day"


def analyze_next_day_errors_for_ticker(ticker, oos, output_dir, err_thresh=2.0):
    print(f"\n{'=' * 75}\n📈 [CNN NEXT-DAY PRICE] DIAGNOSTIC ERROR & BREAK-EVEN AUDIT: [{ticker}]\n{'=' * 75}")
    report = oos.copy()
    d = pd.to_datetime(report["Date"])
    report["Weekday"], report["Month"] = d.dt.weekday, d.dt.month
    report["Error_Reason"] = report.apply(classify_error_reason, axis=1)

    big = report[report["Abs_Price_Error"] >= err_thresh]
    counts = {}
    for reasons in big["Error_Reason"]:
        for r in reasons.split(" | "):
            counts[r] = counts.get(r, 0) + 1
    print(f"🔍 วันที่ error >= {err_thresh:.1f} บาท: {len(big)} จาก {len(report)} วัน")
    for r, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  • {r:42s}: {c:3d} วัน")

    be, friction, slip = break_even_table(ticker, report, "Pred_Return_%", HURDLES, "Pred Return >= {:.1f}%",
                                          require_positive=True)
    print(f"\n💰 BREAK-EVEN (Long-only, ต้นทุนไป-กลับ {friction:.3f}% = ค่าคอม {COMMISSION_ROUNDTRIP_PCT:.3f}% + slippage {slip:.3f}%)")
    print(be.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    os.makedirs(output_dir, exist_ok=True)
    report.to_csv(os.path.join(output_dir, f"error_analysis_{ticker}_next_day.csv"), index=False)
    be.to_csv(os.path.join(output_dir, f"break_even_{ticker}.csv"), index=False)
    return be
