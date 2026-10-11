"""
task1_next_day_price/features/task_features.py (CNN)
-------------------------------------------------------------------------
Features ของ CNN = "รูป" ของราคาย้อนหลังที่จบวัน t (สร้างโดย cnn/build_dataset.py, วิธีแปลงอยู่ใน cnn/common/imaging.py)
  ต่างจาก task เดิมที่เลือก feature เป็นตัวเลขด้วยมือ: CNN ใช้ conv layer เรียนรู้ feature จากรูปเอง
  (Representation Learning: ขอบ/แพทเทิร์นเล็ก -> โครงสร้างใหญ่ขึ้น ตาม Image.pdf)
Target (เหมือน task1_next_day_price เดิม):
  Y_Return_Next = (Close_{t+1} - Close_t) / Close_t
  แปลงกลับเป็นราคา: Pred_Close_Next = Close_t x (1 + Pred_Return)
-------------------------------------------------------------------------
"""

from common.data import load_task_dataset

KIND = "reg"                    # regression -> MSE loss
TARGET_COL = "Y_Return_Next"


def load_task1_dataset(ticker):
    return load_task_dataset(ticker, TARGET_COL)
