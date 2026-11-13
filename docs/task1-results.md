# ผล Task 1 รวมทุกชุด (ML + CNN) พร้อมลิงก์และรูปผลในโปรเจกต์

สรุปผล Task 1 (ทายราคา) ของ ADVANC และ KBANK ทั้ง ML และ CNN ลิงก์ทุกอันเป็น relative path เปิดจาก GitHub หรือ preview ในเครื่องได้เลย
ตัวเลขทุกตัวคัดมาจากไฟล์ผลในโปรเจกต์ ไม่ได้รันใหม่

## ภาพรวม: ผล Task 1 มีกี่ชุด และอยู่ที่ไหน

| ชุด | หุ้น | โมเดล | ทายอะไร | branch | ไฟล์ผลหลัก |
|---|---|---|---|---|---|
| A | ADVANC | ML (Ridge, RF, HistGB, ANN) | ราคาอีก 15 นาที (1m และ 5m) | `final` | [SUMMARY.md](../advanc/ml/task1_price/results/SUMMARY.md) |
| B | ADVANC | ML | ราคาปิดเช้า (ส่งก่อน 09:30) และราคาปิดวัน (ส่งก่อน 13:00) | `final` | [SUMMARY.md](../advanc/ml/task1_session/results/SUMMARY.md), [VAL.md](../advanc/ml/task1_session/results/live/VAL.md) |
| C | ADVANC | CNN (SmallCNN, ภาพแท่งเทียน) | ราคาปิดวัน รอบบ่าย | `final` | [RESULTS.md](../advanc/cnn/task1_session/results/RESULTS.md), [README](../advanc/cnn/task1_session/README.md) |
| D | KBANK | ANN/MLP + CNN | ราคาปิดเช้า/บ่าย | `feat/kbank-task1-session` | [RESULTS_DEVELOPMENT.md](https://github.com/Turatime/CN340/blob/feat/kbank-task1-session/kbank/task1_session/runtime/RESULTS_DEVELOPMENT.md) |
| E | ADVANC + KBANK | CNN ภาพแท่งเทียน 5m (W 5 fold, จูนต้นช่วง, walk-forward ทุก 5 วัน) | ราคาปิดเช้าและราคาปิดวัน | `final` | [REPORT.md](../task1_cnn/results/REPORT.md), [FLOW.md](../task1_cnn/FLOW.md), [DECISION.md](../task1_cnn/DECISION.md) |

หมายเหตุ: `task1_price` (A) เป็นงานรอบก่อน เก็บไว้เทียบ ส่วน `task1_session` (B, C) คือ Task 1 ตาม flow แข่งจริง (วันละ 2 รอบ) ใน branch `task2_ploy_final` ไม่มีผล Task 1 เพิ่มจาก `final` (เป็น Task 2 และ predict.py)

---

## A. ADVANC ML: ราคาอีก 15 นาที (task1_price)

Split: train 9 วัน (1m) หรือ 71 วัน (5m), val 4 วัน, test 4 วัน (20-26 ต.ค. 2026) ดู [README](../advanc/ml/task1_price/README.md)

| interval | โมเดลที่เลือกด้วย val | test RMSE (บาท) | naive RMSE | test / naive |
|---|---|---|---|---|
| 1m | HistGB | 0.7665 | 0.8824 | 0.869 |
| 5m | RandomForest | 0.7934 | 0.9379 | 0.846 |

ข้อสังเกต: ผลดีกว่า naive ชัดแต่ test มีแค่ 4 วัน และจากการวิเคราะห์ใน README ส่วนใหญ่เป็นการเด้งระหว่างราคาเสนอซื้อ/ขาย (bid-ask bounce) ไม่ใช่การทำนายทิศทางจริง

![RMSE ของแต่ละโมเดลเทียบ baseline (1m)](../advanc/ml/task1_price/results/1m/figures/rmse_models_vs_baselines.png)
![RMSE ของแต่ละโมเดลเทียบ baseline (5m)](../advanc/ml/task1_price/results/5m/figures/rmse_models_vs_baselines.png)
![ราคาทายเทียบจริงบน test (5m)](../advanc/ml/task1_price/results/5m/figures/test_predictions.png)
![Train/Val/Test เช็ก overfitting (5m)](../advanc/ml/task1_price/results/5m/figures/overfitting_train_val_test.png)
![เทียบ 1m กับ 5m บน timestamp เดียวกัน](../advanc/ml/task1_price/results/compare/interval_comparison.png)

ไฟล์เพิ่มเติม: [ผลรายโมเดล 1m](../advanc/ml/task1_price/results/1m/scores.csv) · [ผลรายโมเดล 5m](../advanc/ml/task1_price/results/5m/scores.csv) · [ชุดตรวจ leakage 1m](../advanc/ml/task1_price/results/1m/checks.md) · [ชุดตรวจ 5m](../advanc/ml/task1_price/results/5m/checks.md) · [feature ที่เลือก 5m](../advanc/ml/task1_price/results/5m/selected_features.json)

---

## B. ADVANC ML: ราคาปิดเช้าและราคาปิดวัน (task1_session)

### B1. ผลรอบแรก (test 31 ก.ค.-28 ต.ค. 2026, 60 วัน, ก่อนแบ่งข้อมูลใหม่ 29 ต.ค.)

| รอบ | bar | โมเดลที่เลือก | test RMSE | naive RMSE | test / naive | DM p |
|---|---|---|---|---|---|---|
| เช้า (ปิด 12:30) | 1h | RandomForest | 2.9947 | 2.9696 | 1.0085 | 0.570 |
| บ่าย (ปิดวัน) | 30m | HistGB | 1.5136 | 1.6228 | 0.9327 | 0.140 |

### B2. ผลหลัง split สะอาด (val 30 เม.ย.-28 ต.ค. 2026, walk-forward, รันใหม่ 4 พ.ย. บนข้อมูล ADVANC ชุดเต็ม)

หลังพบ selection leakage ในรอบแรก (ดู [design spec](superpowers/specs/2026-10-29-task1-session-clean-split-design.md)) เลือก feature/พารามิเตอร์ใน train เท่านั้น แล้วใช้ val เลือกวิธีต่อรอบ ตัวเลขนี้ซื่อสัตย์กว่า B1

| รอบ | วิธีที่ชนะบน val | val / naive | DM p |
|---|---|---|---|
| เช้า | RandomForest (5m) | 0.997 | 0.45 |
| บ่าย | Logit (step model, 15m) | 0.916 | 0.003 |

รอบเช้าแทบเท่า naive (DM p 0.45) ส่วนรอบบ่ายดีกว่า naive 8.4% และ DM p 0.003 แต่เป็นผลบน val ที่ใช้เลือกวิธี ต้องรอผลจริงตั้งแต่ 29 ต.ค. ตารางเต็ม (รวม HistGB, Average, CNN) อยู่ที่ [VAL.md](../advanc/ml/task1_session/results/live/VAL.md)

**รอบเช้า**

![RMSE ตามโมเดล รอบเช้า](../advanc/ml/task1_session/results/morning/figures/rmse_by_model.png)
![ราคาทายเทียบจริงรายวัน รอบเช้า](../advanc/ml/task1_session/results/morning/figures/test_timeline.png)
![Train/Val/Test รอบเช้า](../advanc/ml/task1_session/results/morning/figures/train_val_test.png)

**รอบบ่าย**

![RMSE ตามโมเดล รอบบ่าย](../advanc/ml/task1_session/results/afternoon/figures/rmse_by_model.png)
![ราคาทายเทียบจริงรายวัน รอบบ่าย](../advanc/ml/task1_session/results/afternoon/figures/test_timeline.png)
![Train/Val/Test รอบบ่าย](../advanc/ml/task1_session/results/afternoon/figures/train_val_test.png)

**เทียบกลุ่ม feature และความถี่ของแท่ง**

![Study A](../advanc/ml/task1_session/results/compare/study_A.png)
![Study B](../advanc/ml/task1_session/results/compare/study_B.png)

ไฟล์เพิ่มเติม: [ML by interval](../advanc/ml/task1_session/results/intervals/ML_INTERVALS.md) · [IMPROVE.md](../advanc/ml/task1_session/results/improve/IMPROVE.md) · [config ที่ล็อกไว้ใช้จริง](../advanc/ml/task1_session/results/live/config.json) · [README](../advanc/ml/task1_session/README.md)

---

## C. ADVANC CNN: ราคาปิดวัน รอบบ่าย (task1_session)

Input เป็นภาพแท่งเทียนขาวดำ 1 channel (แบบ Jiang, Kelly, Xiu 2023) ของแท่งที่ปิดแล้วก่อนเวลาทาย โมเดล SmallCNN (Conv 3x3 → BatchNorm → ReLU → MaxPool ×3 → GAP → Dropout 0.3 → Linear) เฉลี่ย 3 seed

### C1. ผลก่อนแบ่งใหม่ (test 28 ก.ย.-28 ต.ค., 20 วัน, ทาย 12:30)

| โมเดล | test RMSE | test / naive | DM p |
|---|---|---|---|
| cnn_1m | 1.634 | 1.114 | 0.89 |
| cnn_5m | 1.482 | 1.011 | 0.58 |
| cnn_5m_long (290 วัน) | 1.491 | 1.017 | 0.59 |
| ML ensemble (30m) | 1.422 | 0.970 | 0.28 |
| naive | 1.466 | 1.000 | |

README ของ CNN ระบุว่าผลชุดนี้ early stopping บน val ชุดเดียวกับที่รายงาน ค่า val จึงดูดีเกินจริง

### C2. ผลหลัง split สะอาด (walk-forward บน val 120 วัน)

CNN ได้ 1.027 ของ naive รอบเช้า และ 1.011 รอบบ่าย แพ้ naive ทั้งสองรอบและแพ้ ML จึงไม่ได้ใช้ตอนทายจริง ตาราง: [VAL.md](../advanc/ml/task1_session/results/live/VAL.md) · [CNN by interval](../advanc/cnn/task1_session/results/intervals/CNN_INTERVALS.md)

![ตัวอย่างภาพที่ป้อนเข้า CNN (1m 150 แท่ง และ 5m 30 แท่ง)](../advanc/cnn/task1_session/results/example_images.png)

ไฟล์เพิ่มเติม: [scores.csv](../advanc/cnn/task1_session/results/scores.csv) · [test_predictions.csv](../advanc/cnn/task1_session/results/test_predictions.csv) · [training_curves.csv](../advanc/cnn/task1_session/results/training_curves.csv) · [split.json](../advanc/cnn/task1_session/results/split.json)

---

## D. KBANK Task 1 (branch `feat/kbank-task1-session`)

โค้ดและผลอยู่ใน branch นี้เท่านั้น (ไม่มีใน `final`) ไม่มีไฟล์รูปผลใน branch นี้ ลิงก์ไปที่ GitHub:

- [RESULTS_DEVELOPMENT.md](https://github.com/Turatime/CN340/blob/feat/kbank-task1-session/kbank/task1_session/runtime/RESULTS_DEVELOPMENT.md) ผล train/val ของ MLP และ CNN ที่ 1m/5m
- [TRAINING_PLAN.md](https://github.com/Turatime/CN340/blob/feat/kbank-task1-session/kbank/task1_session/runtime/TRAINING_PLAN.md) เกณฑ์เลือกโมเดลที่ตั้งไว้ก่อนรัน
- [DATA_CONTRACT.md](https://github.com/Turatime/CN340/blob/feat/kbank-task1-session/kbank/task1_session/common/DATA_CONTRACT.md) และ [REVIEW_REPORT.md](https://github.com/Turatime/CN340/blob/feat/kbank-task1-session/kbank/task1_session/common/REVIEW_REPORT.md)

ผลหลัก (val เล็กมาก 2-5 วัน): ทุก track แนะนำ naive CNN/MLP ไม่ผ่านเกณฑ์ที่ตั้งไว้ก่อนรัน

| target | MLP | CNN | naive |
|---|---|---|---|
| เช้า (full history, val 5 วัน) | 3.0929 | 2.5099 | 2.7928 |
| บ่าย continuous (val 5 วัน) | 1.9677 | 2.1327 | 1.9494 |
| บ่าย feed-day-end (val 5 วัน) | 1.6193 | 1.6368 | 1.6125 |

---

## E. CNN ภาพแท่งเทียน ทั้งสองหุ้น (`task1_cnn`, 13 พ.ย. 2026)

ใช้วัน, fold, ราคาฐาน และตัววัดเดียวกับ `task1_ml` (184 วัน 5 fold + 10 วันไม่แตะ) ภาพ 32×90 พิกเซล 30 แท่ง 5m ในช่วงเดียวกัน (ไม่ข้ามพักเที่ยง)
ขั้น A หาจำนวนวัน train, ขั้น B จูนต้นแต่ละช่วงด้วย 20 วันก่อนช่วง, ขั้น C walk-forward เทรนใหม่ทุก 5 วัน (เท่า ML), ขั้น D 10 วันไม่แตะ

| ชุด | W | CNN ratio ± SE | ML ที่ดีสุด (v3) | 10 วันไม่แตะ | ส่งตัวไหน |
|---|---|---|---|---|---|
| ADVANC เช้า | 125 | 1.029 ± 0.011 | 0.999 | 1.000 | ML เดิม |
| ADVANC บ่าย | 125 | 1.034 ± 0.015 | 0.970 | 1.000 | ML เดิม |
| KBANK เช้า | 40 | 0.985 ± 0.020 | 0.993 | 0.909 | naive |
| KBANK บ่าย | 60 | 1.022 ± 0.009 | 1.000 | 0.953 | naive |

CNN ไม่ผ่านกติกาที่ตั้งไว้ก่อนรัน ([DECISION.md](../task1_cnn/DECISION.md)) ในชุดไหนเลย KBANK เช้าใกล้สุด (ดีกว่า ML และ naive แต่ไม่เกิน 1 SE, DM p 0.13) รายละเอียดและไดอะแกรมอยู่ใน [REPORT.md](../task1_cnn/results/REPORT.md)

---

## สรุปข้ามชุด: ML เทียบ CNN

| ประเด็น | ผล |
|---|---|
| ADVANC รอบบ่าย (split สะอาด) | ML (Logit) 0.916 ของ naive vs CNN 1.011 |
| ADVANC รอบเช้า (split สะอาด) | ML (RF) 0.997 vs CNN 1.027 |
| KBANK | naive ชนะหรือเสมอทุก track (ชุด D); CNN ชุด E: เช้า 0.985 (ไม่ผ่าน 1 SE), บ่าย 1.022 |
| CNN ทั้งสองหุ้น ชุด E (184 วัน) | ADVANC 1.029 / 1.034, KBANK 0.985 / 1.022 (เช้า / บ่าย) ไม่มีชุดผ่านเกณฑ์ |
| ความมั่นใจทางสถิติ | ADVANC รอบบ่าย DM p 0.003 (บน val) ส่วนรอบเช้าและ KBANK ยังมากกว่า 0.05 |

ML ดีกว่า CNN ทั้งสองรอบ ADVANC รอบบ่ายเป็นรอบเดียวที่ชนะ naive อย่างมีนัยสำคัญบน val ส่วนที่เหลือตรงกับที่อาจารย์ชี้เรื่องดีกว่าเดาสุ่มเล็กน้อยแล้วใช้จริงไม่ได้

## โยงกับ checklist ของอาจารย์ปอ

อ้างอิง [อาจารย์ปอคอมเม้น.md](../../อาจารย์ปอคอมเม้น.md)

| ข้อ | สถานะใน Task 1 | ดูที่ |
|---|---|---|
| 1 ช่วง test สั้นลง / walk-forward | ทำแล้วใน B2 และ C2 (refit ทุก 5 วัน ML, ทุก 20 วัน CNN) | [VAL.md](../advanc/ml/task1_session/results/live/VAL.md), [design spec](superpowers/specs/2026-10-29-task1-session-clean-split-design.md) |
| 2 Session gaps | session split แยกเช้า/บ่าย (ทายราคาปิดเช้าและปิดวันแยกรอบ) | [task1_session README](../advanc/ml/task1_session/README.md) |
| 6 วาดโครงสร้าง CNN ตามโค้ดจริง | ยังไม่ทำ มีสเปกใน [CNN README](../advanc/cnn/task1_session/README.md) (Conv 3x3 ×3) | ต้องวาดใหม่ |
| 7 Metric เดียวกัน | ทุกชุดใช้ RMSE (บาท) เทียบ naive และตรวจ DM p | ตารางด้านบน |
| 8-9 Financial metrics, Buy & Hold | ยังไม่มีใน Task 1 | ต้องทำเพิ่ม |
| 10 สไลด์ side-by-side ADVANC กับ KBANK | ยังไม่ทำ ตัวเลขข้างบนใช้ตั้งต้นได้ แต่ทั้งสองหุ้นใช้ split และ protocol ต่างกัน เทียบตรงไม่ได้ | |

หมายเหตุเรื่อง CWT/Spectrogram: Task 1 CNN ใช้ภาพแท่งเทียน ไม่ใช่ CWT (ผล CWT/spectrogram อยู่ใน branch `feat/spectrogram-cnn` ซึ่งไม่ได้รวมในเอกสารนี้)
