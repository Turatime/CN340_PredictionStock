"""
task1_next_day_price/models/model_factory.py (CNN)
-------------------------------------------------------------------------
"โมเดลผู้เข้าแข่งขัน" ในแต่ละ fold = ConvNet โครงเดียวกัน (cnn/common/cnn_model.py) บนรูป 4 แบบ
  CNN-candle, CNN-stft, CNN-cwt, CNN-gaf
เลือกผู้ชนะด้วย Inner-Val loss (เหมือนที่ task เดิมเลือกระหว่าง RandomForest / CatBoost / Ridge / ...)
Task 1 = Regression: output 1 ค่า = Y_Return_Next (standardized) | loss = MSE
-------------------------------------------------------------------------
"""

from common.cnn_model import describe
from common.data import METHODS


def get_task1_cnn_candidates():
    return {f"CNN-{m}": m for m in METHODS}


def architecture_report(shapes):
    """shapes: {method: (H, W)} -> markdown ตารางขนาด output/พารามิเตอร์ทีละชั้น ของทุกแบบรูป"""
    parts = []
    for m, hw in shapes.items():
        table, total = describe(hw)
        parts.append(f"### CNN-{m} (input 1 x {hw[0]} x {hw[1]}) — {total:,} parameters\n\n{table}\n")
    return "\n".join(parts)
