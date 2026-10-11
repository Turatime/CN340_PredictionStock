# 🎯 Task 2 (Next-Day) ด้วย 2D CNN: ทายทิศทางราคาปิดวันถัดไป (ขึ้น / ไม่ขึ้น) — KBANK

> โครงเดียวกับ [`task2_next_day_direction`](../../../task2_next_day_direction/) เดิม แต่เปลี่ยนโมเดลเป็น **CNN** ตามเนื้อหา Sheet Final และเปลี่ยน input เป็น **รูป**

## 1. โจทย์
1. ณ สิ้นวัน $t$ ทายว่า $Close_{t+1} > Close_t$ หรือไม่
2. Target (เหมือน task เดิม): `Y_Direction_Next` = 1 ถ้าขึ้น, 0 ถ้าลงหรือเท่าเดิม
3. KBANK มีวันที่ราคาปิดเท่าเดิม ~17% วันขึ้นจึงมีแค่ ~43% → ถ้าฝึกตรง ๆ CNN จะทาย "ไม่ขึ้น" ทุกวัน ได้ Accuracy เท่ากับ Naive แต่ Recall = 0 (Image.pdf "High Accuracy Can Be Misleading") จึงฝึกด้วย BCE ถ่วงน้ำหนัก `pos_weight = #คลาส0 / #คลาส1` ของชุดฝึก
4. Benchmark: **Naive Majority** (ทายคลาสที่เจอบ่อยสุดใน train ทุกวัน) · ดู Balanced Accuracy, F1, Precision, Recall, AUC ประกอบ ไม่ดู Accuracy อย่างเดียว

## 2. Input = รูป (`features/`)
แปลงตารางเป็นรูป 1 รูปต่อวัน ด้วย [`cnn/build_dataset.py`](../../build_dataset.py) (วิธีแปลงอยู่ใน [`cnn/common/imaging.py`](../../common/imaging.py))

| แบบรูป | ใช้ข้อมูล | ขนาด | แกน |
|---|---|---|---|
| `candle` | OHLC + Volume 32 วัน | 64 x 64 | ราคา x เวลา (กราฟแท่งเทียน) |
| `stft` | log-return 64 วัน | 17 x 25 | ความถี่ x เวลา (spectrogram แบบที่อาจารย์ยกตัวอย่าง) |
| `cwt` | log-return 64 วัน | 32 x 64 | scale x เวลา (wavelet) |
| `gaf` | log-return 64 วัน | 64 x 64 | วัน x วัน (Gramian Angular Field) |

- รูปวัน $t$ ใช้ข้อมูลถึงวัน $t$ เท่านั้น (`build_dataset.py --selfcheck` ตรวจว่าแก้ข้อมูลหลังวัน $t$ แล้วรูปไม่เปลี่ยน)
- Normalize รูปด้วย mean/std ของชุดฝึกเท่านั้น
- ตัวอย่างรูป: [`cnn/plots/KBANK_image_examples.png`](../../plots/KBANK_image_examples.png)

## 3. โมเดล CNN (`models/`) ตาม Sheet Final
```
Input 1 x H x W
 -> [Conv 3x3 (P=1, S=1) -> ReLU -> MaxPool 2x2 (S=2)] x 3   ส่วนสกัด feature (8, 16, 16 filters)
 -> Flatten -> Dropout 0.3 -> Fully-Connected -> 1 ค่า        ส่วนตัดสินใจ (= logit -> sigmoid = P(Up))
```
- ขนาด output: conv $H' = (H - K + 2P)/S + 1$ (P=1 จึงไม่หด) · pool $H' = \lfloor (H-K)/S \rfloor + 1$ (หดครึ่ง)
- พารามิเตอร์ conv $= C_{out} \times (C_{in} \times K \times K + 1)$ · ตารางทีละชั้นของทุกแบบรูปอยู่ใน [`models/architecture_KBANK.md`](models/architecture_KBANK.md) (รวม ~3.6k–4.6k พารามิเตอร์)
- ฝึก: Loss = **Binary Cross-Entropy ถ่วงน้ำหนัก (pos_weight)** · ทาย "ขึ้น" เมื่อ P(Up) >= 0.5 · Adam lr 1e-3 · weight decay 1e-3 · batch 32 · early stopping (patience 8, สูงสุด 50 epoch) · เฉลี่ย 3 seed
- "โมเดลผู้เข้าแข่งขัน" = CNN โครงเดียวกันบนรูป 4 แบบ (CNN-candle / stft / cwt / gaf) แทน RandomForest / CatBoost / ... ของ task เดิม

## 4. Train / Val / Test (`run.py`)
3-Fold Rolling Walk-Forward + Embargo 5 วัน (ช่วงวันที่ทั้งหมดอยู่ใน `backtest/wfv_splits_KBANK.csv`, ภาพรวม [`cnn/plots/KBANK_split_timeline.png`](../../plots/KBANK_split_timeline.png))

| Fold | Inner-Train (ฝึก) | Inner-Val (เลือกแบบรูป + epoch) | Train-Full (ฝึกโมเดลสุดท้าย) | Test (วัดผลครั้งเดียว) |
|---|---|---|---|---|
| 1 | 519 วัน: 2021-04-07 → 2023-06-01 | 132 วัน: 2023-06-12 → 2023-12-21 | 656 วัน | 168 วัน: 2024-01-03 → 2024-12-30 |
| 2 | 512 วัน: 2022-01-04 → 2024-02-09 | 130 วัน: 2024-02-19 → 2024-12-23 | 647 วัน | 241 วัน: 2025-01-02 → 2025-12-30 |
| 3 | 512 วัน: 2023-01-03 → 2025-06-04 | 130 วัน: 2025-06-12 → 2025-12-23 | 647 วัน | 157 วัน: 2026-01-05 → 2026-08-27 |

> จำนวนวันน้อยกว่าปฏิทินซื้อขายจริง เพราะตัดแท่งค้าง (Volume = 0, OHLC เท่ากันหมด) ที่ Yahoo ไม่มีข้อมูลออก 83 วัน ส่วนใหญ่อยู่ปี 2024 (ดู `cnn/common/data.py`)

1. **Inner-Train → Inner-Val:** ฝึก CNN ทุกแบบรูป + early stopping แล้วเลือกแบบรูปที่ val loss ต่ำสุด (ไม่ดู Test)
2. **Train-Full → Test:** ฝึกใหม่ทั้งช่วง Train ด้วยจำนวน epoch จากข้อ 1 แล้วทดสอบบน Test **ครั้งเดียว**
3. Fold 1 มีข้อมูลฝึกน้อยกว่า task เดิมเล็กน้อย เพราะรูปแรกต้องมีข้อมูลย้อนหลัง 64 วัน (เริ่ม 2021-04-07)

## 5. ไฟล์ผลลัพธ์
| โฟลเดอร์ | ไฟล์ |
|---|---|
| `backtest/` | `oos_predictions_KBANK.csv` (มี `Prob_Up` ให้ task4 ใช้) · `fold_summary` · `model_comparison` · `wfv_splits` · `error_analysis_KBANK_next_day.csv` · `break_even` |
| `plots/` | confusion matrix · P(Up) timeline · model comparison · training curves · conv1 filters · feature maps |
| `models/` | `KBANK_task2_cnn_<แบบรูป>_fold3.pt` · `architecture_KBANK.md` |

รัน: `~/.venvs/cn340-cnn/bin/python cnn/kbank/task2_next_day_direction/run.py` (ติดตั้งดู [`cnn/README.md`](../../README.md))

## 6. ผลลัพธ์ (ส่วนนี้ run.py เขียนเองทุกครั้งที่รัน)

<!-- RESULTS:START -->
_อัปเดตอัตโนมัติโดย run.py · 2026-10-11 23:07 · seeds=3, max epochs=50, patience=8_

### ผลบน Test ของแบบรูปที่ชนะ Inner-Val (OOS 566 วัน)
| Fold | Winner (Inner-Val) | Test Acc (%) | Balanced Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | AUC | Naive Majority (%) | p-value |
|---|---|---|---|---|---|---|---|---|---|
| Fold 1 (2024) | CNN-candle | 52.98 | 52.98 | 58.64 | 52.34 | 66.67 | 0.56 | 50.00 | 0.24 |
| Fold 2 (2025) | CNN-candle | 54.36 | 52.90 | 42.71 | 49.40 | 37.61 | 0.55 | 54.77 | 0.58 |
| Fold 3 (2026) | CNN-gaf | 45.22 | 45.61 | 50.57 | 44.90 | 57.89 | 0.43 | 51.59 | 0.95 |
| **Mean** |  | 50.85 | 50.50 | 50.64 | 48.88 | 54.06 | 0.51 | 52.12 | 0.59 |

### เทียบ CNN บนรูปแต่ละแบบ (Test Balanced Accuracy % · ใช้ดูเท่านั้น ไม่ได้ใช้เลือกโมเดล)
| แบบรูป | Fold 1 | Fold 2 | Fold 3 | Avg | Chosen (folds) |
|---|---|---|---|---|---|
| CNN-candle | 52.98 | 52.90 | 49.46 | 51.78 | 1,2 |
| CNN-stft | 47.02 | 53.36 | 50.64 | 50.34 |  |
| CNN-cwt | 46.43 | 52.37 | 45.58 | 48.13 |  |
| CNN-gaf | 51.19 | 50.08 | 45.61 | 48.96 | 3 |

### Break-even (Long-only ถือข้ามคืน เมื่อ P(Up) ผ่านเกณฑ์, หักค่าคอม + slippage)
| Rule | Trades | Skipped | Win Rate (%) | Net Return (%) | Net PnL (THB) | Max Drawdown (%) | Fees+Slippage (THB) |
|---|---|---|---|---|---|---|---|
| P(Up) >= 0.50 | 288 | 278 | 48.96 | -73.65 | -73,654.56 | -73.48 | 198,831.06 |
| P(Up) >= 0.55 | 142 | 424 | 52.11 | -48.30 | -48,301.87 | -47.97 | 98,034.76 |
| P(Up) >= 0.60 | 51 | 515 | 43.14 | -26.17 | -26,169.56 | -27.28 | 35,209.67 |
| P(Up) >= 0.65 | 12 | 554 | 33.33 | -9.33 | -9,327.18 | -8.70 | 8,284.63 |

### กราฟ
![confusion matrix](plots/KBANK_cm_direction_next_day.png)
![P(Up) timeline](plots/KBANK_prob_up_timeline.png)
![model comparison](plots/KBANK_model_comparison.png)
![training curves](plots/KBANK_training_curves.png)
![conv1 filters](plots/KBANK_conv1_filters.png)
![feature maps](plots/KBANK_feature_maps.png)
<!-- RESULTS:END -->
