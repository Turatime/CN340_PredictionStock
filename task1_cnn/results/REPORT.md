# Task 1 CNN (แท่งเทียน → พิกเซล): ผล ADVANC และ KBANK

สร้างด้วย `python -m task1_cnn.report` ตัวเลขทุกตัวมาจากไฟล์ใน `results/` วิธีทำอยู่ที่ [FLOW.md](../FLOW.md)

ตัววัด: `ratio = RMSE ของราคาที่ส่ง (ปัด tick) ÷ RMSE ของ naive` บนวันเดียวกัน ต่ำกว่า 1 = ดีกว่า naive
184 วัน (20 ม.ค.–28 ต.ค. 2026) 5 fold และ 10 วันไม่แตะ (29 ต.ค.–11 พ.ย.) ชุดเดียวกับ `task1_ml`

## A. จำนวนวัน train (W)

ตรึงโมเดลค่าตั้งต้น (30 แท่ง 5m, lr 1e-3, 3 seed) เปลี่ยนแค่ W ทายเป็นบล็อก 20 วัน เทรนใหม่ทุกบล็อก
ค่าในตาราง = ratio รวม 184 วัน (CNN ใช้ λ ที่เลือกจาก holdout; ในวงเล็บ = CNN ดิบ λ = 1)

| ชุด | 20 | 40 | 60 | 80 | 125 | all | เลือก (ต่ำสุด) | สั้นสุดใน 1 SE |
|---|---|---|---|---|---|---|---|---|
| ADVANC เช้า | 1.078 (1.102) | 1.081 (1.228) | 1.019 (1.083) | 1.013 (1.063) | 1.002 (1.060) | 1.008 (1.012) | 125 (1.002 ± 0.022) | 60 (1.019) |
| ADVANC บ่าย | 1.066 (1.098) | 1.038 (1.044) | 1.018 (1.037) | 1.047 (1.092) | 1.009 (1.034) | 1.010 (1.027) | 125 (1.009 ± 0.012) | 60 (1.018) |
| KBANK เช้า | 1.000 (1.029) | 0.983 (1.015) | 1.061 (1.087) | 1.037 (1.090) | 0.992 (1.021) | 1.010 (1.006) | 40 (0.983 ± 0.025) | 20 (1.000) |
| KBANK บ่าย | 1.051 (1.109) | 1.013 (1.080) | 0.998 (1.048) | 1.014 (1.102) | 1.008 (1.083) | 1.024 (1.070) | 60 (0.998 ± 0.021) | 40 (1.013) |

กราฟ: [ADVANC เช้า](window/full/ADVANC_morning.png) · [ADVANC บ่าย](window/full/ADVANC_afternoon.png) · [KBANK เช้า](window/full/KBANK_morning.png) · [KBANK บ่าย](window/full/KBANK_afternoon.png)

## B. จูนต้นแต่ละช่วง (ใน 20 วันก่อนช่วงเท่านั้น)

ตัวเลือก: ค่าตั้งต้น, lr 3e-4, width 8, หัว flat (เก็บตำแหน่ง), 15 แท่ง, `train_on=full` (เทรนเฉพาะภาพที่แท่งครบ 30 หรือ 15 แท่ง), `train_on=forecast` (เทรนด้วยภาพตอนทายวันละ 1 ภาพ) เปลี่ยนจากค่าตั้งต้นเมื่อดีกว่าเกิน 1 SE เท่านั้น

| หุ้น | รอบ | 1 | 2 | 3 | 4 | 5 | live |
|---|---|---|---|---|---|---|---|
| ADVANC | afternoon | train_on=forecast | train_on=forecast | head=flat | width=8 | default | default |
| ADVANC | morning | head=flat | train_on=forecast | train_on=forecast | head=flat | train_on=forecast | default |
| KBANK | afternoon | train_on=forecast | train_on=full | width=8 | train_on=full | n_bars=15,train_on=full | default |
| KBANK | morning | default | train_on=forecast | train_on=full | train_on=forecast | train_on=forecast | default |

## C. Walk-forward 5 fold และ D. 10 วันไม่แตะ

| ticker | round | window | fold1 | fold2 | fold3 | fold4 | fold5 | ratio | se | raw_ratio | dm_p_vs_naive | hit_when_moved | days_moved | passes | live_ratio | ml_model | ml_ratio | dm_p_vs_ml |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ADVANC | afternoon | 125 | 1.000 | 1.061 | 1.084 | 1.017 | 1.038 | 1.034 | 0.015 | 1.037 | 0.996 | 0.447 | 47 | False | 1.000 | HistGB (unified) | 0.970 | 0.999 |
| ADVANC | morning | 125 | 1.042 | 1.004 | 1.027 | 1.060 | 1.000 | 1.029 | 0.011 | 1.061 | 0.875 | 0.474 | 57 | False | 1.000 | HistGB (unified) | 0.999 | 0.935 |
| KBANK | afternoon | 60 | 1.000 | 1.000 | 1.014 | 1.044 | 1.031 | 1.022 | 0.009 | 1.022 | 0.956 | 0.273 | 11 | False | 0.953 | RandomForest (unified) | 1.000 | 0.956 |
| KBANK | morning | 40 | 0.997 | 1.053 | 0.958 | 0.939 | 0.993 | 0.985 | 0.020 | 0.988 | 0.133 | 0.615 | 39 | False | 0.909 | HistGB (unified) | 0.993 | 0.304 |

- `ratio` รวม 184 วัน, `se` = SE ของ 5 fold, `raw_ratio` = CNN ไม่หด (λ = 1)
- `dm_p_vs_naive` / `dm_p_vs_ml`: Diebold–Mariano แบบด้านเดียว ค่าต่ำ = CNN ดีกว่า
- `passes`: ratio < 1 − SE (เกณฑ์เดียวกับ ML)
- `hit_when_moved`: สัดส่วนทายทิศถูกในวันที่ CNN ไม่ส่งเท่า naive

## Decision (กติกาใน [DECISION.md](../DECISION.md) เขียนไว้ก่อนเห็นผล B–D)

| ชุด | 1. ชนะ naive เกิน 1 SE | 2. ดีกว่า ML | 3. 10 วันไม่แตะ ≤ 1 | ส่ง |
|---|---|---|---|---|
| ADVANC บ่าย | False | False | True | ML (advanc/ml/task1_session/predict.py) |
| ADVANC เช้า | False | False | True | ML (advanc/ml/task1_session/predict.py) |
| KBANK บ่าย | False | False | True | naive |
| KBANK เช้า | False | True | True | naive |

## สถาปัตยกรรม

![architecture](architecture.png)

| ชั้น | ขนาดออก | พารามิเตอร์ |
|---|---|---|
| Input | 1x32x90 | 0 |
| Conv2d | 16x32x90 | 160 |
| BatchNorm2d | 16x32x90 | 32 |
| ReLU | 16x32x90 | 0 |
| MaxPool2d | 16x16x45 | 0 |
| Conv2d | 32x16x45 | 4,640 |
| BatchNorm2d | 32x16x45 | 64 |
| ReLU | 32x16x45 | 0 |
| MaxPool2d | 32x8x22 | 0 |
| Conv2d | 64x8x22 | 18,496 |
| BatchNorm2d | 64x8x22 | 128 |
| ReLU | 64x8x22 | 0 |
| MaxPool2d | 64x4x11 | 0 |
| AdaptiveAvgPool2d | 64x1x1 | 0 |
| Flatten | 64 | 0 |
| Dropout | 64 | 0 |
| Linear | 1 | 65 |
| **รวม** | | **23,585** |

## ภาพที่ป้อนเข้า

![examples](example_images.png)
