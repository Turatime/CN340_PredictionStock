# 🎲 Task 3 (Next-Day) ด้วย 2D CNN: ทายเลขคู่ / คี่ ของราคาปิดวันถัดไป — KBANK

> โครงเดียวกับ [`task3_next_day_evenodd`](../../../task3_next_day_evenodd/) เดิม แต่เปลี่ยนโมเดลเป็น **CNN** ตามเนื้อหา Sheet Final และเปลี่ยน input เป็น **รูป**

## 1. โจทย์
1. ณ สิ้นวัน $t$ ทายว่าหลักบาทของ **ราคาปิดจริง** วันถัดไป $\lfloor CloseRaw_{t+1} \rfloor$ เป็นเลขคู่หรือคี่ (เช่น 150.50 → 150 → คู่)
2. Target: `Y_EvenOdd_Next` = 1 ถ้าเลขคู่, 0 ถ้าเลขคี่
3. Benchmark: **Naive Majority** · ดู Balanced Accuracy, F1, AUC ประกอบ
4. **ต่างจาก task3 เดิม (แก้ตาม `MODELS_V2_PLAN.md` ข้อ 2.4):** `Close` ในไฟล์ข้อมูลหลักเป็นราคาปรับปันผล (`Close` = `Adj Close`) ช่วง 2024–2025 ตรงช่องราคา SET แค่ ~1% label จึงใช้ราคาดิบ `Close_Raw` จาก `data/KBANK_raw_close_2021_2026.csv` (สร้างด้วย `python3 cnn/fetch_raw_prices.py`) ซึ่งตรงช่องราคา 100% และใช้ `floor` แทน `round` เพราะราคา KBANK ลงท้าย .50 ราวครึ่งหนึ่งของวัน และ `np.round` ปัด .5 ไปหาเลขคู่เสมอ ส่วนรูป (input) ยังใช้ราคาปรับปันผล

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
 -> Flatten -> Dropout 0.3 -> Fully-Connected -> 1 ค่า        ส่วนตัดสินใจ (= logit -> sigmoid = P(Even))
```
- ขนาด output: conv $H' = (H - K + 2P)/S + 1$ (P=1 จึงไม่หด) · pool $H' = \lfloor (H-K)/S \rfloor + 1$ (หดครึ่ง)
- พารามิเตอร์ conv $= C_{out} \times (C_{in} \times K \times K + 1)$ · ตารางทีละชั้นของทุกแบบรูปอยู่ใน [`models/architecture_KBANK.md`](models/architecture_KBANK.md) (รวม ~3.6k–4.6k พารามิเตอร์)
- ฝึก: Loss = **Binary Cross-Entropy ถ่วงน้ำหนัก (pos_weight)** · ทาย "คู่" เมื่อ P(Even) >= 0.5 · Adam lr 1e-3 · weight decay 1e-3 · batch 32 · early stopping (patience 8, สูงสุด 50 epoch) · เฉลี่ย 3 seed
- "โมเดลผู้เข้าแข่งขัน" = CNN โครงเดียวกันบนรูป 4 แบบ (CNN-candle / stft / cwt / gaf) แทน RandomForest / CatBoost / ... ของ task เดิม

## 4. Train / Val / Test (`run.py`)
3-Fold Rolling Walk-Forward + Embargo 5 วัน (ช่วงวันที่ทั้งหมดอยู่ใน `backtest/wfv_splits_KBANK.csv`, ภาพรวม [`cnn/plots/KBANK_split_timeline.png`](../../plots/KBANK_split_timeline.png))

| Fold | Inner-Train (ฝึก) | Inner-Val (เลือกแบบรูป + epoch) | Train-Full (ฝึกโมเดลสุดท้าย) | Test (วัดผลครั้งเดียว) |
|---|---|---|---|---|
| 1 | 519 วัน: 2021-04-07 → 2023-06-01 | 132 วัน: 2023-06-12 → 2023-12-21 | 656 วัน | 243 วัน: 2024-01-03 → 2024-12-30 |
| 2 | 572 วัน: 2022-01-04 → 2024-05-14 | 145 วัน: 2024-05-23 → 2024-12-23 | 722 วัน | 242 วัน: 2025-01-02 → 2025-12-30 |
| 3 | 573 วัน: 2023-01-03 → 2025-05-13 | 145 วัน: 2025-05-21 → 2025-12-23 | 723 วัน | 157 วัน: 2026-01-05 → 2026-08-27 |

> ข้อมูลปี 2024 มีแท่งค้างจาก Yahoo (Volume = 0) 75 วัน ซ่อมด้วยราคาจริงจาก TradingView แล้ว (`data/fill_stale_bars.py`) และลบวันหยุด SET 7 วันในปี 2026

1. **Inner-Train → Inner-Val:** ฝึก CNN ทุกแบบรูป + early stopping แล้วเลือกแบบรูปที่ val loss ต่ำสุด (ไม่ดู Test)
2. **Train-Full → Test:** ฝึกใหม่ทั้งช่วง Train ด้วยจำนวน epoch จากข้อ 1 แล้วทดสอบบน Test **ครั้งเดียว**
3. Fold 1 มีข้อมูลฝึกน้อยกว่า task เดิมเล็กน้อย เพราะรูปแรกต้องมีข้อมูลย้อนหลัง 64 วัน (เริ่ม 2021-04-07)

## 5. ไฟล์ผลลัพธ์
| โฟลเดอร์ | ไฟล์ |
|---|---|
| `backtest/` | `oos_predictions_KBANK.csv` · `fold_summary` · `model_comparison` · `wfv_splits` · `error_analysis_KBANK_next_day.csv` · `yearly_diagnostic_KBANK.csv` |
| `plots/` | confusion matrix · yearly diagnostic · model comparison · training curves · conv1 filters · feature maps |
| `models/` | `KBANK_task3_cnn_<แบบรูป>_fold3.pt` · `architecture_KBANK.md` |

รัน: `~/.venvs/cn340-cnn/bin/python cnn/kbank/task3_next_day_evenodd/run.py` (ติดตั้งดู [`cnn/README.md`](../../README.md))

## 6. ผลลัพธ์ (ส่วนนี้ run.py เขียนเองทุกครั้งที่รัน)

<!-- RESULTS:START -->
_อัปเดตอัตโนมัติโดย run.py · 2026-10-12 00:05 · seeds=3, max epochs=50, patience=8_

### ผลบน Test ของแบบรูปที่ชนะ Inner-Val (OOS 642 วัน)
| Fold | Winner (Inner-Val) | Test Acc (%) | Balanced Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | AUC | Naive Majority (%) | p-value |
|---|---|---|---|---|---|---|---|---|---|
| Fold 1 (2024) | CNN-candle | 52.67 | 50.49 | 63.49 | 54.64 | 75.76 | 0.50 | 45.68 | 0.22 |
| Fold 2 (2025) | CNN-gaf | 49.59 | 49.42 | 52.71 | 54.40 | 51.13 | 0.50 | 54.96 | 0.96 |
| Fold 3 (2026) | CNN-stft | 47.13 | 46.94 | 42.76 | 44.93 | 40.79 | 0.47 | 48.41 | 0.79 |
| **Mean** |  | 49.80 | 48.95 | 52.99 | 51.32 | 55.89 | 0.49 | 49.68 | 0.66 |

### เทียบ CNN บนรูปแต่ละแบบ (Test Balanced Accuracy % · ใช้ดูเท่านั้น ไม่ได้ใช้เลือกโมเดล)
| แบบรูป | Fold 1 | Fold 2 | Fold 3 | Avg | Chosen (folds) |
|---|---|---|---|---|---|
| CNN-candle | 50.49 | 46.54 | 46.48 | 47.84 | 1 |
| CNN-stft | 52.12 | 52.17 | 46.94 | 50.41 | 3 |
| CNN-cwt | 49.19 | 53.32 | 51.86 | 51.46 |  |
| CNN-gaf | 52.91 | 49.42 | 48.26 | 50.20 | 2 |

### รายปี: สัดส่วนเลขคู่, ความแม่น, สัดส่วนราคาดิบที่ตรงช่องราคา SET (ควร = 100%) และวันที่ราคาลงท้าย .50
| Year | Days | Actual Even (%) | Pred Even (%) | Test Acc (%) | Balanced Acc (%) | Raw close on SET tick grid (%) | Ends in .50 (%) |
|---|---|---|---|---|---|---|---|
| 2024.0 | 243.0 | 54.3 | 75.3 | 52.7 | 50.5 | 100.0 | 48.6 |
| 2025.0 | 242.0 | 55.0 | 51.7 | 49.6 | 49.4 | 100.0 | 54.1 |
| 2026.0 | 157.0 | 48.4 | 43.9 | 47.1 | 46.9 | 100.0 | 22.3 |

### กราฟ
![confusion matrix](plots/KBANK_cm_evenodd_next_day.png)
![yearly](plots/KBANK_yearly_diagnostic.png)
![model comparison](plots/KBANK_model_comparison.png)
![training curves](plots/KBANK_training_curves.png)
![conv1 filters](plots/KBANK_conv1_filters.png)
![feature maps](plots/KBANK_feature_maps.png)
<!-- RESULTS:END -->
