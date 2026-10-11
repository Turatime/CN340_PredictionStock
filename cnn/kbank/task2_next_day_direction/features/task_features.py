"""
task2_next_day_direction/features/task_features.py (CNN)
-------------------------------------------------------------------------
Features ของ CNN = "รูป" ของราคาย้อนหลังที่จบวัน t (สร้างโดย cnn/build_dataset.py, วิธีแปลงอยู่ใน cnn/common/imaging.py)
  conv layer เรียนรู้ feature จากรูปเอง แทนการเลือก indicator ด้วยมือแบบ task เดิม
Target (เหมือน task2_next_day_direction เดิม):
  Y_Direction_Next = 1 ถ้า Close_{t+1} > Close_t, 0 ถ้าลงหรือเท่าเดิม
  KBANK มีวันราคาเท่าเดิม ~17% จึงมีคลาส 1 แค่ ~43% -> ฝึกด้วย BCE ถ่วงน้ำหนัก (cnn/common/trainer.py)
-------------------------------------------------------------------------
"""

from common.data import load_task_dataset

KIND = "clf"                    # binary classification -> BCE loss
TARGET_COL = "Y_Direction_Next"
CLASS_LABELS = ("Down/Flat", "Up")


def load_task2_dataset(ticker):
    return load_task_dataset(ticker, TARGET_COL)
