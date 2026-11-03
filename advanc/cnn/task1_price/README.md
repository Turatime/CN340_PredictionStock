# ADVANC CNN Task 1: ราคาอีก 15 นาที (แผน)

ยังไม่ได้ทำ แผนรวมอยู่ใน `advanc/cnn/README.md`

- Input: ภาพ `candle` และ `cwt` ของ 60 นาทีล่าสุด สร้างจากแท่งที่ปิดแล้ว ณ เวลาที่ทาย
- Output: ผลตอบแทน 15 นาทีเป็น bps (target เดียวกับ `advanc/ml/task1_price`)
- Metric: RMSE เป็นบาท เทียบ naive (ราคาไม่เปลี่ยน) และ drift และเทียบกับโมเดล ML ที่ดีที่สุดบนวัน test เดียวกัน
- Split: ใช้ `advanc/ml/task1_price/data/splits.py` (train / val 4 วัน / test 4 วัน) ไม่สร้างใหม่
