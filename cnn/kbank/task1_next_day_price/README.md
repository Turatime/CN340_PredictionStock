# 📈 Task 1 (Next-Day) ด้วย 2D CNN: ทำนายราคาปิดวันถัดไป ($Close_{t+1}$) — KBANK

> โครงเดียวกับ [`task1_next_day_price`](../../../task1_next_day_price/) เดิม แต่เปลี่ยนโมเดลเป็น **Convolutional Neural Network (CNN)** ตามเนื้อหา Sheet Final (lecture_5 + Image.pdf) และเปลี่ยน input จาก feature ตัวเลขเป็น **รูป**

## 1. โจทย์
1. ณ สิ้นวัน $t$ มีราคา OHLCV ของวัน $t$ และอดีตครบ → ทายราคาปิดวันถัดไป $Close_{t+1}$
2. Target (เหมือน task เดิม): $Y\_Return_{t+1} = \frac{Close_{t+1} - Close_t}{Close_t}$ แล้วแปลงกลับ $\widehat{Close}_{t+1} = Close_t \times (1 + \widehat{Y\_Return}_{t+1})$
3. Benchmark: **Naive (No-Change)** $\widehat{Close}_{t+1} = Close_t$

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
 -> Flatten -> Dropout 0.3 -> Fully-Connected -> 1 ค่า        ส่วนตัดสินใจ (= return ที่ทำนาย)
```
- ขนาด output: conv $H' = (H - K + 2P)/S + 1$ (P=1 จึงไม่หด) · pool $H' = \lfloor (H-K)/S \rfloor + 1$ (หดครึ่ง)
- พารามิเตอร์ conv $= C_{out} \times (C_{in} \times K \times K + 1)$ · ตารางทีละชั้นของทุกแบบรูปอยู่ใน [`models/architecture_KBANK.md`](models/architecture_KBANK.md) (รวม ~3.6k–4.6k พารามิเตอร์)
- ฝึก: Loss = **MSE** · Adam lr 1e-3 · weight decay 1e-3 · batch 32 · early stopping (patience 8, สูงสุด 50 epoch) · เฉลี่ย 3 seed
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
| `backtest/` | `oos_predictions_KBANK.csv` (ให้ task4 ใช้) · `fold_summary` · `model_comparison` · `wfv_splits` · `error_analysis_KBANK_next_day.csv` · `break_even` |
| `plots/` | actual vs pred · model comparison · training curves · conv1 filters · feature maps |
| `models/` | `KBANK_task1_cnn_<แบบรูป>_fold3.pt` (โมเดล Fold 3 สำหรับใช้งานต่อ) · `architecture_KBANK.md` |

รัน: `~/.venvs/cn340-cnn/bin/python cnn/kbank/task1_next_day_price/run.py` (ติดตั้งดู [`cnn/README.md`](../../README.md))

## 6. ผลลัพธ์ (ส่วนนี้ run.py เขียนเองทุกครั้งที่รัน)

<!-- RESULTS:START -->
_อัปเดตอัตโนมัติโดย run.py · 2026-10-12 00:06 · seeds=3, max epochs=50, patience=8_

### ผลบน Test ของแบบรูปที่ชนะ Inner-Val (OOS 642 วัน, หน่วยบาท)
| Fold | Winner (Inner-Val) | Test RMSE | Test MAE | Dir Acc (%) | Naive RMSE | Beat Naive (฿) |
|---|---|---|---|---|---|---|
| Fold 1 (2024) | CNN-stft | 1.351 | 0.990 | 47.325 | 1.351 | 0.000 |
| Fold 2 (2025) | CNN-stft | 1.876 | 1.322 | 50.826 | 1.884 | 0.007 |
| Fold 3 (2026) | CNN-gaf | 2.720 | 2.008 | 45.860 | 2.744 | 0.024 |
| **Mean** |  | 1.982 | 1.440 | 48.004 | 1.993 | 0.010 |

### เทียบ CNN บนรูปแต่ละแบบ (Test RMSE บาท · ใช้ดูเท่านั้น ไม่ได้ใช้เลือกโมเดล)
| แบบรูป | Fold 1 | Fold 2 | Fold 3 | Avg | Chosen (folds) |
|---|---|---|---|---|---|
| CNN-candle | 1.353 | 1.880 | 2.744 | 1.992 |  |
| CNN-stft | 1.351 | 1.876 | 2.721 | 1.983 | 1,2 |
| CNN-cwt | 1.356 | 1.877 | 2.731 | 1.988 |  |
| CNN-gaf | 1.354 | 1.881 | 2.720 | 1.985 | 3 |

### Break-even (Long-only ถือข้ามคืน, หักค่าคอม + slippage)
| Rule | Trades | Skipped | Win Rate (%) | Net Return (%) | Net PnL (THB) | Max Drawdown (%) | Fees+Slippage (THB) |
|---|---|---|---|---|---|---|---|
| Pred Return >= 0.0% | 560 | 82 | 46.79 | -95.77 | -95,772.44 | -95.74 | 391,426.64 |
| Pred Return >= 0.3% | 4 | 638 | 50.00 | -0.82 | -816.21 | -2.70 | 2,795.90 |
| Pred Return >= 0.5% | 0 | 642 | nan | 0.00 | 0.00 | 0.00 | 0.00 |
| Pred Return >= 0.7% | 0 | 642 | nan | 0.00 | 0.00 | 0.00 | 0.00 |
| Pred Return >= 1.0% | 0 | 642 | nan | 0.00 | 0.00 | 0.00 | 0.00 |

### กราฟ
![actual vs pred](plots/KBANK_actual_vs_pred_price_next_day.png)
![model comparison](plots/KBANK_model_comparison.png)
![training curves](plots/KBANK_training_curves.png)
![conv1 filters](plots/KBANK_conv1_filters.png)
![feature maps](plots/KBANK_feature_maps.png)
<!-- RESULTS:END -->
