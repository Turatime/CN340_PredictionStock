# ADVANC ML Task 2: ทิศทางอีก 15 นาที (แผน)

ยังไม่ได้ทำ จะใช้โครงเดียวกับ `advanc/ml/task1_price/` แทบทั้งหมด

## นิยาม

- ทายทุกแท่งที่ปิดในช่วงเช้า/บ่าย มองไปข้างหน้า 15 นาที ในช่วงเดียวกันของวันเดียวกัน
- `y_up = 1` ถ้า close(t+15) > close(t) ถ้าเท่าเดิมหรือลง = 0 (ราคาเท่าเดิมเกิดบ่อยมาก 45-47% ของแถว เพราะราคาขยับทีละ 1 บาท ต้องรายงานสัดส่วนนี้คู่กับผลเสมอ)

## ใช้ซ้ำจาก Task 1

- `data/` (loader, splits) และ `features/` ทั้งหมด รวม feature ข้ามความถี่
- forward + backward feature selection (เปลี่ยนตัววัดเป็น log loss)
- การเช็ก leakage L1-L5 และ normalization N1

## สิ่งที่เปลี่ยน

| เรื่อง | Task 1 | Task 2 |
|---|---|---|
| โมเดล | Ridge, RandomForest, HistGB, ANN (regressor) | LogisticRegression, RandomForest, HistGB, ANN (classifier) |
| Metric | RMSE (บาท) | Accuracy, Balanced Accuracy, AUC, p-value (binomial test แบบไม่นับแถวที่ซ้อนกัน) |
| Baseline | naive, drift | majority class, "ทิศเดียวกับ 15 นาทีที่แล้ว" |
| ตรวจ overfitting | skill เทียบ naive บน train vs val | AUC บน train vs val |

ทำเหมือน Task 1: เทียบ 1m กับ 5m บน timestamp เดียวกัน เลือกตัวหลักจาก val แล้วลองเอาอีกความถี่มาเป็น feature
