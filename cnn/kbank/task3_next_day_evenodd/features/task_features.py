"""
task3_next_day_evenodd/features/task_features.py (CNN)
-------------------------------------------------------------------------
Features ของ CNN = "รูป" ของราคาย้อนหลังที่จบวัน t (สร้างโดย cnn/build_dataset.py, วิธีแปลงอยู่ใน cnn/common/imaging.py)
Target:
  Y_EvenOdd_Next = 1 ถ้า floor(Close_Raw_{t+1}) เป็นเลขคู่, 0 ถ้าเป็นเลขคี่   (เช่น 150.50 -> 150 -> คู่)
ต่างจาก task3 เดิม 2 จุด (แก้ตาม MODELS_V2_PLAN.md ข้อ 2.4):
  - ใช้ราคาดิบ Close_Raw (ราคาที่ซื้อขายจริง) ไม่ใช่ Close ในไฟล์ซึ่งเป็นราคาปรับปันผล
  - ใช้ floor ไม่ใช่ round: np.round(x.5) ปัดไปหาเลขคู่เสมอ ราคาลงท้าย .50 (~47% ของวัน) จะถูกนับเป็นคู่หมด
-------------------------------------------------------------------------
"""

from common.data import load_task_dataset

KIND = "clf"                    # binary classification -> BCE loss
TARGET_COL = "Y_EvenOdd_Next"
CLASS_LABELS = ("Odd", "Even")


def load_task3_dataset(ticker):
    return load_task_dataset(ticker, TARGET_COL)
