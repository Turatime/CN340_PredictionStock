# ADVANC CNN

**ทำแล้ว:** `task1_session/` CNN ทายราคาปิดวันในรอบบ่าย (Task 1 ตาม flow จริง) เทียบ 1m กับ 5m ดูผลที่ `task1_session/README.md`

ส่วนที่เหลือของไฟล์นี้คือแผนเดิมสำหรับงานทายราคาอีก 15 นาที (`task1_price/`) ซึ่งยังไม่ได้ทำ

แผนนี้ใช้ข้อมูล การแบ่ง train/val/test, target, baseline และ metric ชุดเดียวกับ `advanc/ml/task1_price/` เพื่อให้ผล CNN เทียบกับ ML ได้ตรงๆ บนวัน test เดียวกัน (2026-10-20 ถึง 2026-10-26)

## สิ่งที่เหมือน ML ทุกอย่าง

- ทายทุกแท่งที่ปิดในช่วงเช้า 10:00-12:30 และบ่าย 14:00-16:30 มองไปข้างหน้า 15 นาที ไม่ข้ามพักเที่ยง/ข้ามคืน
- ใช้ `advanc/ml/task1_price/data/` (loader, targets, splits) ซ้ำ ไม่เขียนใหม่
- ทำทั้ง 1m และ 5m เทียบกันบน timestamp เดียวกัน (ทุก 5 นาที)
- Task 1 วัดด้วย RMSE (บาท) เทียบ naive และ drift · Task 2 วัดด้วย Accuracy, Balanced Accuracy, AUC เทียบ majority

## Input ที่จะลอง (ตามแผน `docs/superpowers/plans/2026-10-27-intraday-1m.md` Task 9)

| แบบ | ภาพ | ที่มา |
|---|---|---|
| `candle` | กราฟแท่งเทียน + volume ขาวดำ 64×64 ของ 60 นาทีล่าสุด | Jiang, Kelly, Xiu (2023) "(Re-)Imag(in)ing Price Trends", *Journal of Finance* 78(6) |
| `cwt` | continuous wavelet transform (Ricker) ของผลตอบแทน 32 สเกล × 64 แท่ง | ชีท `Sheet Final/lecture_5.pdf`, `Sheet Final/CNN-Image.pdf` และ `origin/main:cnn/common/imaging.py` |
| `gaf` (ถ้ามีเวลา) | Gramian Angular Field ของ close | Wang, Oates (2015) "Imaging Time-Series to Improve Classification and Imputation", *IJCAI* |

ภาพสร้างจากแท่งที่ปิดแล้วเท่านั้น (ใช้การเช็ก L1 แบบเดียวกับ ML: ตัดข้อมูลหลัง t ทิ้งแล้วสร้างภาพใหม่ต้องได้ภาพเดิม)

## โมเดล

- `SmallCNN`: Conv3×3 → BatchNorm → ReLU → MaxPool ×3 → Global Average Pool → Dropout → Linear ตามโครงในชีท `Sheet Final/lecture_6.pdf` และ `CN340 CNN Stanford.pdf` (`340 ปีที่แล้ว`)
- Task 1 ออก 1 ค่า (ผลตอบแทน bps) loss = MSE · Task 2 ออก 1 logit loss = BCE
- เทรน 3 seed (0, 1, 2) แล้วเฉลี่ย เพราะ CNN กับข้อมูลน้อยผลแกว่งตาม seed
- early stopping บน fold ในชุด train (ไม่ใช้ val/test)
- PyTorch 2.2.2 CPU (`requirements-cnn.txt` ตอนเริ่มทำ)

## ข้อควรระวังที่รู้ล่วงหน้า

- ข้อมูล 1m มี 17 วันที่ใช้ได้ ภาพของแถวติดกันซ้อนกัน 59/60 แท่ง ข้อมูลอิสระจริงน้อยกว่าจำนวนภาพมาก (ปัญหาเดียวกับรอบก่อนใน `ploy-v2/spectro_cnn/README.md` ของ branch `feat/spectrogram-cnn`)
- จากผล ML ราคาอีก 15 นาทีส่วนใหญ่อธิบายได้ด้วยการเด้งระหว่างราคาเสนอซื้อ/ขาย (ดู `advanc/ml/task1_price/README.md`) ซึ่ง feature ตัวเลขจับได้ตรงกว่าภาพ ต้องเทียบกับ ML บนวัน test เดียวกันแล้วรายงานตามจริง

## โครงไฟล์ที่จะสร้าง

```
advanc/cnn/
├── README.md            (ไฟล์นี้)
├── common/              imaging.py, model.py, learner.py, __init__.py
├── task1_price/         run.py, README.md, results/
└── task2_direction/     run.py, README.md, results/
```

ลำดับ: ทำ `task1_price` ก่อน (เทียบกับ ML Task 1 ที่มีผลแล้ว) → `task2_direction` หลัง ML Task 2 เสร็จ
