"""
task3_next_day_evenodd/models/model_factory.py (CNN)
-------------------------------------------------------------------------
"โมเดลผู้เข้าแข่งขัน" ในแต่ละ fold = ConvNet โครงเดียวกัน (cnn/common/cnn_model.py) บนรูป 4 แบบ
  CNN-candle, CNN-stft, CNN-cwt, CNN-gaf -> เลือกผู้ชนะด้วย Inner-Val loss
Task 3 = Binary Classification: output 1 ค่า = logit ของ "เลขคู่" -> sigmoid = P(Even) | loss = BCE (ถ่วงน้ำหนัก)
-------------------------------------------------------------------------
"""

from common.cnn_model import describe
from common.data import METHODS


def get_task3_cnn_candidates():
    return {f"CNN-{m}": m for m in METHODS}


def architecture_report(shapes):
    parts = []
    for m, hw in shapes.items():
        table, total = describe(hw)
        parts.append(f"### CNN-{m} (input 1 x {hw[0]} x {hw[1]}) — {total:,} parameters\n\n{table}\n")
    return "\n".join(parts)
