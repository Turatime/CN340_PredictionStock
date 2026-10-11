"""
cnn/common/splits.py
-------------------------------------------------------------------------
แบ่ง Train / Val / Test แบบเดียวกับ run.py ของ task เดิม (3-Fold Rolling Walk-Forward)
  Fold 1: Train 2021–2023 -> Test 2024
  Fold 2: Train 2022–2024 -> Test 2025
  Fold 3: Train 2023–2025 -> Test 2026
- แบ่งตาม "วันที่" ตอนโหลด ไม่แยกเป็นไฟล์ เพราะ 3 fold ใช้ช่วงเวลาซ้อนกัน
- Embargo 5 วันทำการ: ตัดท้าย Train ก่อนถึง Test และเว้นระหว่าง Inner-Train กับ Inner-Val
- Inner-Val = 20% ท้ายของ Train ใช้เลือกแบบรูป (method) + จำนวน epoch (early stopping)
- Train-Full = Inner-Train + Inner-Val ใช้ฝึกโมเดลสุดท้ายก่อนทดสอบ
- Test ใช้ประเมินครั้งเดียวหลังเลือกทุกอย่างเสร็จแล้ว
-------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd

EMBARGO_DAYS = 5
INNER_TRAIN_RATIO = 0.80

WALK_FORWARD_FOLDS = [
    {"fold": 1, "train_start": "2021-01-01", "train_end": "2023-12-31",
     "test_start": "2024-01-01", "test_end": "2024-12-31", "label": "Fold 1 (2024)"},
    {"fold": 2, "train_start": "2022-01-01", "train_end": "2024-12-31",
     "test_start": "2025-01-01", "test_end": "2025-12-31", "label": "Fold 2 (2025)"},
    {"fold": 3, "train_start": "2023-01-01", "train_end": "2025-12-31",
     "test_start": "2026-01-01", "test_end": "2026-12-31", "label": "Fold 3 (2026)"},
]


def wfv_splits(dates, embargo=EMBARGO_DAYS):
    """คืน list ของ fold แต่ละ fold มี index array: inner_train, inner_val, train_full, test"""
    d = pd.to_datetime(np.asarray(dates))
    out = []
    for f in WALK_FORWARD_FOLDS:
        tr = np.where((d >= f["train_start"]) & (d <= f["train_end"]))[0]
        te = np.where((d >= f["test_start"]) & (d <= f["test_end"]))[0]
        tr = tr[:-embargo] if embargo > 0 else tr              # purge ท้าย train ก่อนถึง test
        k = int(len(tr) * INNER_TRAIN_RATIO)
        out.append(dict(f, inner_train=tr[:k - embargo], inner_val=tr[k:], train_full=tr, test=te))
    return out


def split_table(dates):
    """ตารางสรุปช่วงวันที่ของแต่ละชุดข้อมูล (บันทึกเป็น CSV ให้ตรวจได้)"""
    d = pd.to_datetime(np.asarray(dates))
    rows = []
    for s in wfv_splits(dates):
        for key, name in (("inner_train", "Inner-Train"), ("inner_val", "Inner-Val"),
                          ("train_full", "Train-Full"), ("test", "Test")):
            idx = s[key]
            rows.append({"Fold": s["fold"], "Set": name, "Start": d[idx[0]].strftime("%Y-%m-%d"),
                         "End": d[idx[-1]].strftime("%Y-%m-%d"), "Days": len(idx)})
    return pd.DataFrame(rows)
