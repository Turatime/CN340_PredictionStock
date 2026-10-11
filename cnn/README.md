# 🧠 2D Convolutional Neural Network (CNN) for Stock Trading (KBANK)

> **โครงงานวิจัยและทดลองพิเศษ วิชา CN340 Machine Learning**  
> การประยุกต์ใช้โมเดล **2D CNN** จากเนื้อหาการบรรยาย **Sheet Final (`lecture_5.pdf` และ `Image.pdf`)** เข้ากับข้อมูลตลาดหุ้นไทย (SET: KBANK) ผ่านการแปลงข้อมูลตาราง (Tabular Time-Series) เป็นรูปภาพ 2 มิติ (2D Images) 4 รูปแบบ และทดสอบด้วย **3-Fold Rolling Walk-Forward Validation (WFV)** ภายใต้เงื่อนไข **Zero Data Leakage**

---

## 📑 สารบัญ
1. [ที่มาและแนวคิด (Motivation & Financial Formulation)](#1-ที่มาและแนวคิด-motivation--financial-formulation)
2. [การแปลงข้อมูลตารางเป็นรูปภาพ 4 รูปแบบ (Tabular-to-Image Representations)](#2-การแปลงข้อมูลตารางเป็นรูปภาพ-4-รูปแบบ-tabular-to-image-representations)
3. [สถาปัตยกรรมโมเดล 2D CNN (Model Architecture ตาม Sheet Final)](#3-สถาปัตยกรรมโมเดล-2d-cnn-model-architecture-ตาม-sheet-final)
4. [ระเบียบวิธีวิจัยและป้องกัน Data Leakage (3-Fold Rolling WFV & Embargo)](#4-ระเบียบวิธีวิจัยและป้องกัน-data-leakage-3-fold-rolling-wfv--embargo)
5. [โครงสร้างระบบและไฟล์งาน (Project Structure)](#5-โครงสร้างระบบและไฟล์งาน-project-structure)
6. [ผลการทดลองและการเปรียบเทียบ Benchmark (Experimental Results)](#6-ผลการทดลองและการเปรียบเทียบ-benchmark-experimental-results)
7. [การวิเคราะห์ผลลัพธ์และอภิปรายเชิงวิชาการ (Academic & Quant Discussion)](#7-การวิเคราะห์ผลลัพธ์และอภิปรายเชิงวิชาการ-academic--quant-discussion)
8. [คู่มือการติดตั้งและวิธีรัน (Setup & Execution Guide)](#8-คู่มือการติดตั้งและวิธีรัน-setup--execution-guide)

---

## 1. ที่มาและแนวคิด (Motivation & Financial Formulation)

ในโมดูลหลักของโปรเจกต์ โมเดลที่ใช้คือ Tabular Machine Learning (เช่น CatBoost, Random Forest, XGBoost, Ridge Regression) ซึ่งรับอินพุตเป็นตัวเลขฟีเจอร์ทางเทคนิคและสถิติ อย่างไรก็ตาม ในหัวข้อบรรยาย **Sheet Final** อาจารย์ได้สอนเรื่อง **Convolutional Neural Networks (CNN)** สำหรับข้อมูลภาพและสัญญาณ (เช่น ตัวอย่าง Spectrogram / STFT จากสัญญาณเสียงในห้องเรียน)

### ปัญหาและความท้าทาย:
1. **ข้อมูลหุ้นเป็นข้อมูลอนุกรมเวลาตาราง (OHLCV):** 2D CNN ต้องการอินพุตที่มีมิติความกว้าง x ความยาว ($H \times W$) และมี Spatial Locality
2. **การแปลงข้อมูล:** ต้องเปลี่ยนหน้าต่างข้อมูลราคาในอดีตให้กลายเป็น **รูปภาพ 2 มิติ (1 รูป ต่อ 1 วันทำการ $t$)** โดยห้ามเกิด Data Leakage ข้อมูลหลังวัน $t$ เด็ดขาด
3. **การออกแบบ Task:** จำลองโครงสร้าง 4 Task ให้เทียบเคียงกับโมดูลเดิมของโปรเจกต์:
   - **Task 1 (Price):** ณ สิ้นวัน $t$ ทำนายราคาปิดวันถัดไป ($Close_{t+1}$) ผ่าน Return: $Y\_Return_{t+1} = \frac{Close_{t+1} - Close_t}{Close_t}$
   - **Task 2 (Direction):** ณ สิ้นวัน $t$ ทำนายทิศทางราคาปิดวันถัดไป ($Close_{t+1} > Close_t$) ผ่าน Binary Classification
   - **Task 3 (Even/Odd):** ณ สิ้นวัน $t$ ทำนายเลขคู่หรือคี่ของหลักบาทของราคาปิดจริง $\lfloor CloseRaw_{t+1} \rfloor$ (การทดลองทางวิชาการ / control task)
   - **Task 4 (Trading Simulation):** นำสัญญาณทำนาย Out-of-Sample จาก Task 1 และ 2 มาจำลองเทรดจริงแบบ Long-only ด้วยกติกาและต้นทุนเดียวกับ `task4_trading` เดิม (Commission 0.168% ต่อขา + ครึ่ง tick)

---

## 2. การแปลงข้อมูลตารางเป็นรูปภาพ 4 รูปแบบ (Tabular-to-Image Representations)

สร้างชุดข้อมูลรูปภาพผ่าน [`cnn/build_dataset.py`](file:///Users/timemy/Desktop/CN340/Stock%20trading/cnn/build_dataset.py) โดยฟังก์ชันการแปลงอยู่ใน [`cnn/common/imaging.py`](file:///Users/timemy/Desktop/CN340/Stock%20trading/cnn/common/imaging.py):

| รูปแบบ | อินพุตที่ใช้ | ขนาดภาพ ($H \times W$) | แกนภาพ ($Y \times X$) | คำอธิบายทางเทคนิค |
|---|---|---|---|---|
| **`candle`** | Open, High, Low, Close, Volume 32 วัน | **$64 \times 64$** | ราคา $\times$ เวลา | วาดแท่งเทียน Candlestick และ Volume bar ด้านบนเป็นภาพ Grayscale 8-bit |
| **`stft`** | Log-return 64 วัน | **$17 \times 25$** | ความถี่ $\times$ เวลา | Short-Time Fourier Transform Spectrogram (ตามตัวอย่างที่อาจารย์ยกในห้องเรียน) คำนวณ magnitude spectrum |
| **`cwt`** | Log-return 64 วัน | **$32 \times 64$** | Scale ความถี่ $\times$ เวลา | Continuous Wavelet Transform ใช้ Ricker (Mexican Hat) Wavelet สกัด multi-scale frequency dynamics |
| **`gaf`** | Log-return 64 วัน | **$64 \times 64$** | เวลา $\times$ เวลา | Gramian Angular Summation Field (GASF) แปลง time-series เป็นพิกัดเชิงขั้วแล้วหา correlation ระหว่างจุดเวลา |

![ตัวอย่างรูปภาพ KBANK](file:///Users/timemy/Desktop/CN340/Stock%20trading/cnn/plots/KBANK_image_examples.png)

### 🛡️ กลไกป้องกัน Data Leakage ของภาพ:
* **Causal Window:** รูปภาพของวันทำการ $t$ จะใช้ข้อมูลจนถึงสิ้นวัน $t$ เท่านั้น
* **Self-Check Audit:** รันคำสั่ง `build_dataset.py --selfcheck` ซึ่งจะสุ่มเลือกวัน $t$ จำนวน 15 จุด แล้วทดลองเปลี่ยนค่าข้อมูลราคาในอนาคต ($t+1$ ถึงสิ้นสุดข้อมูล) แบบสุ่ม แล้วตรวจสอบว่าภาพวัน $t$ ต้อง **เหมือนเดิมทุกพิกเซล (100% Identity Match)**
* **Fold-Isolated Scaling:** ข้อมูลภาพ **ไม่ถูก Normalization รวมล่วงหน้า** แต่จะ fit Mean และ Std จากชุด `Inner-Train` ของแต่ละ Fold เท่านั้น

---

## 3. สถาปัตยกรรมโมเดล 2D CNN (Model Architecture ตาม Sheet Final)

โครงสร้างโมเดลนิยามใน [`cnn/common/cnn_model.py`](file:///Users/timemy/Desktop/CN340/Stock%20trading/cnn/common/cnn_model.py) ยึดตามหลักสูตร Sheet Final (`lecture_5.pdf` หน้า 60–75 และ `Image.pdf`):

```
อินพุต: รูปภาพ 1 ช่อง (1 x H x W)
  │
  ├─ [Block 1] Conv2D(1 -> 8, kernel=3x3, padding=1, stride=1) ──► ReLU ──► MaxPool2D(kernel=2x2, stride=2)
  ├─ [Block 2] Conv2D(8 -> 16, kernel=3x3, padding=1, stride=1) ──► ReLU ──► MaxPool2D(kernel=2x2, stride=2)
  └─ [Block 3] Conv2D(16 -> 16, kernel=3x3, padding=1, stride=1) ──► ReLU ──► MaxPool2D(kernel=2x2, stride=2)
  │
  ├─ Flatten ──► Dropout(p=0.3)
  └─ Linear(Fully-Connected) ──► Output (1 ค่า: Task 1 = Return, Task 2/3 = Logit)
```

### การคำนวณมิติและพารามิเตอร์ (Formula Verification):
1. **มิติหลัง Convolution:** $H' = \lfloor \frac{H - K + 2P}{S} \rfloor + 1$  
   เมื่อ $K=3, P=1, S=1 \implies H' = H$ (ขนาดไม่หดตัว)
2. **มิติหลัง Max Pooling:** $H' = \lfloor \frac{H - K}{S} \rfloor + 1$  
   เมื่อ $K=2, S=2 \implies H' = \lfloor H/2 \rfloor$ (ขนาดลดลงครึ่งหนึ่งในแต่ละมิติ)
3. **จำนวนพารามิเตอร์ Conv:** $\text{Params} = C_{out} \times (C_{in} \times K_H \times K_W + 1)$
4. **พารามิเตอร์รวมทั้งโมเดล:** อยู่ระหว่าง **3,600 – 4,600 parameters** (โมเดลขนาดเล็กและกระชับ เหมาะสมกับข้อมูลหุ้นรายวัน 1,303 ตัวอย่าง เพื่อป้องกัน Overfitting อย่างเคร่งครัด)

### การฝึกสอนโมเดล (Training & Regularization):
* **Optimizer:** Adam (Learning rate = $1 \times 10^{-3}$, Weight decay = $1 \times 10^{-3}$)
* **Batch Size:** 32
* **Early Stopping:** ตรวจสอบ Validation Loss บน `Inner-Val` (Patience = 8 epochs, Max epochs = 50)
* **Multi-seed Averaging:** ฝึก 3 Seeds อิสระ (0, 1, 2) แล้วเฉลี่ยคำทำนายเพื่อลด Variance
* **Objective Loss:**
  * **Task 1:** Mean Squared Error (MSE)
  * **Task 2 & 3:** Weighted Binary Cross-Entropy (`BCEWithLogitsLoss`) ถ่วงน้ำหนักคลาสด้วย $\text{pos\_weight} = \frac{N_{\text{neg}}}{N_{\text{pos}}}$ เพื่อป้องกันโมเดลทายคลาสเสียงข้างมากคลาสเดียว (ตรงตาม `Image.pdf`: "High Accuracy Can Be Misleading")

---

## 4. ระเบียบวิธีวิจัยและป้องกัน Data Leakage (3-Fold Rolling WFV & Embargo)

ใช้กระบวนการ **3-Fold Rolling Walk-Forward Validation (WFV)** พร้อม **5-Day Embargo Gap** ตามมาตรฐาน Time-Series Quantitative Research (ดูใน [`cnn/common/splits.py`](file:///Users/timemy/Desktop/CN340/Stock%20trading/cnn/common/splits.py)):

![Walk-Forward Timeline KBANK](file:///Users/timemy/Desktop/CN340/Stock%20trading/cnn/plots/KBANK_split_timeline.png)

### ตารางช่วงเวลาของแต่ละ Fold (รวม Out-of-Sample 642 วัน: 2024–2026):
| Fold | สภาวะตลาด (Market Regime) | Inner-Train (เทรน 80%) | Embargo | Inner-Val (คัดเลือกโมเดล 20%) | Embargo | Train-Full (เทรนรอบสุดท้าย) | Test OOS (ทดสอบ 1 ครั้ง) |
|---|---|---|---|---|---|---|---|
| **Fold 1** | Post-COVID Recovery & Inflation | 519 วัน (2021-04-07 → 2023-06-01) | 5 วัน | 132 วัน (2023-06-12 → 2023-12-21) | 5 วัน | 656 วัน (2021-04-07 → 2023-12-21) | **243 วัน (2024-01-03 → 2024-12-30)** |
| **Fold 2** | Bear to Bull Transition | 572 วัน (2022-01-04 → 2024-05-14) | 5 วัน | 145 วัน (2024-05-23 → 2024-12-23) | 5 วัน | 722 วัน (2022-01-04 → 2024-12-23) | **242 วัน (2025-01-02 → 2025-12-30)** |
| **Fold 3** | High Interest Rate & Late Bull | 573 วัน (2023-01-03 → 2025-05-13) | 5 วัน | 145 วัน (2025-05-21 → 2025-12-23) | 5 วัน | 723 วัน (2023-01-03 → 2025-12-23) | **157 วัน (2026-01-05 → 2026-08-27)** |

### ขั้นตอนการเลือกโมเดล (Two-Stage WFV Pipeline):
1. **Stage 1 (Inner Model Selection):** ฝึก CNN บนภาพทั้ง 4 รูปแบบ (candle, stft, cwt, gaf) บนชุด `Inner-Train` และประเมินบน `Inner-Val` รูปแบบที่ให้ Val Loss ต่ำที่สุดจะได้รับเลือกเป็น **"Winner"** พร้อมบันทึก Best Epoch
2. **Stage 2 (Full Retrain & Out-of-Sample Evaluation):** ฝึกโมเดลรูปแบบ Winner ซ้ำด้วยชุด `Train-Full` ทั้งหมด (รวม Inner-Train + Inner-Val) ด้วยจำนวน Best Epoch จาก Stage 1 แล้วนำไปทำนายบนชุด `Test OOS` **เพียงครั้งเดียวเด็ดขาด** (ไม่มีการจูนบน Test)

---

## 5. โครงสร้างระบบและไฟล์งาน (Project Structure)

```
cnn/
├── build_dataset.py               # สคริปต์แปลงตาราง OHLCV เป็นรูปภาพ .npz พร้อม --selfcheck
├── run_all.py                     # สคริปต์รัน pipeline ทั้งหมด (task1-3 ขนานกัน แล้วต่อด้วย task4)
├── requirements-cnn.txt           # requirements เฉพาะของโมดูล CNN (torch==2.2.2, numpy<2)
├── PROGRESS.md                    # เอกสารติดตามความคืบหน้าของงาน CNN
├── README.md                      # เอกสารอธิบายภาพรวมของโมดูล CNN (ไฟล์นี้)
│
├── common/                        # โมดูลกลางที่ทุก task ใช้ร่วมกัน
│   ├── cnn_model.py               # สถาปัตยกรรม 2D CNN ตาม Sheet Final
│   ├── imaging.py                 # ฟังก์ชันแปลงราคาเป็นรูปภาพ 4 แบบ (candle, stft, cwt, gaf)
│   ├── splits.py                  # 3-Fold Rolling Walk-Forward Split + 5-day Embargo
│   ├── trainer.py                 # ระบบเทรน PyTorch, Early Stopping, Multi-seed Averaging
│   ├── wfv.py                     # Two-Stage WFV Loop (Inner-Val Selection -> Test Evaluation)
│   ├── metrics.py                 # การคำนวณตัวชี้วัด (RMSE, MAE, Acc, Bal Acc, F1, AUC, Sharpe)
│   ├── cnn_plots.py               # สร้างกราฟสรุปผล (Filters, Feature Maps, Curves, Confusion Matrix)
│   ├── trading.py                 # กลไกจำลองการเทรด Long-only + Commission + Slippage
│   ├── report.py                  # ระบบอัปเดตสรุปผลเข้า README.md ของแต่ละ task อัตโนมัติ
│   └── data.py                    # ค่าคงที่และ Path การจัดการไฟล์
│
├── plots/                         # กราฟภาพรวมระดับโปรเจกต์
│   ├── KBANK_image_examples.png   # ตัวอย่างภาพ 4 รูปแบบข้ามช่วงเวลาต่างๆ
│   └── KBANK_split_timeline.png   # แผนภาพช่วงเวลา Train / Val / Test ของ 3 Fold
│
└── kbank/                         # โฟลเดอร์งานหุ้น KBANK แยกตาม Task
    ├── images/                    # ไฟล์ชุดข้อมูลภาพ .npz (candle, stft, cwt, gaf)
    ├── logs/                      # Log การฝึกโมเดลแต่ละ Task
    ├── task1_next_day_price/      # Task 1: พยากรณ์ราคาปิดวันถัดไป
    │   ├── run.py                 # สคริปต์รัน Task 1
    │   ├── README.md              # คำอธิบายและผลลัพธ์ของ Task 1
    │   ├── backtest/              # ไฟล์ OOS Predictions, Split CSVs, Fold Summary
    │   ├── models/                # Checkpoint โมเดล .pt และ architecture.md
    │   └── plots/                 # Actual vs Pred, Filters, Feature Maps, Curves, Benchmark
    ├── task2_next_day_direction/  # Task 2: พยากรณ์ทิศทางขึ้น/ลงวันถัดไป
    │   ├── run.py                 # สคริปต์รัน Task 2
    │   ├── README.md              # คำอธิบายและผลลัพธ์ของ Task 2
    │   ├── backtest/              # ไฟล์ OOS Probabilities, Classification Metrics
    │   ├── models/                # Checkpoint โมเดล .pt และ architecture.md
    │   └── plots/                 # Confusion Matrix, P(Up) Timeline, Filters, Feature Maps
    ├── task3_next_day_evenodd/    # Task 3: พยากรณ์เลขคู่/คี่ของราคาปิดวันถัดไป
    │   ├── run.py                 # สคริปต์รัน Task 3
    │   ├── README.md              # คำอธิบายและผลลัพธ์ของ Task 3
    │   ├── backtest/              # Yearly Diagnostics, Classification Metrics
    │   ├── models/                # Checkpoint โมเดล .pt และ architecture.md
    │   └── plots/                 # Confusion Matrix, Yearly Grid Realism, Filters, Feature Maps
    └── task4_trading/             # Task 4: การจำลองการเทรดเชิงปริมาณจากสัญญาณ CNN
        ├── run.py                 # สคริปต์รัน Task 4 Backtest
        ├── README.md              # คำอธิบายและผลลัพธ์ของ Task 4
        ├── backtest/              # ผลลัพธ์กลยุทธ์ และ Daily Position Matrix
        └── plots/                 # Equity Curves เปรียบเทียบกับ Buy & Hold
```

---

## 6. ผลการทดลองและการเปรียบเทียบ Benchmark (Experimental Results)

การทดลองรันจริงบนชุดข้อมูลหุ้น **KBANK (Out-of-Sample รวม 642 วัน: 2024-01-03 ถึง 2026-08-27)** โดยเฉลี่ย 3 Seeds ต่อโมเดล สรุปผลเปรียบเทียบระหว่าง **2D CNN**, **Naive Baseline** และ **โมเดลเดิมของโปรเจกต์ (Tabular Machine Learning)** ดังนี้:

### 📊 ตารางสรุปภาพรวมเปรียบเทียบทุก Task (KBANK OOS 642 วัน)

> ข้อมูลทั้ง CNN และโมเดลเดิมใช้ไฟล์ที่ซ่อมแท่งค้างแล้ว (`data/fill_stale_bars.py`) และ OOS วันเดียวกัน · Task 3 ของโมเดลเดิมยังใช้ `round` บนราคาปรับปันผล ส่วน CNN ใช้ `floor` บนราคาดิบ จึงเทียบ Task 3 ได้คร่าว ๆ

| Task | ตัวชี้วัดหลัก (Metric) | 2D CNN (ค่าเฉลี่ย 3 Fold) | Naive Baseline | โมเดลเดิมของโปรเจกต์ (Tabular ML) | สรุปเชิงปริมาณ |
|---|---|:---:|:---:|:---:|---|
| **Task 1: Next-Day Price** | **Test RMSE (บาท)** | **1.982 ฿** | 1.993 ฿ | 1.993 ฿ | ดีกว่า Naive 0.011 บาท (0.6%, เสมอกัน) · Dir Acc 48.0% |
| **Task 2: Next-Day Direction** | **Test Accuracy (%)** | **54.94%** | 52.53% (Majority) | 51.60% (CatBoost/SVM) | สูงกว่า Majority 2.4 จุด · Balanced Acc 54.59%, AUC 0.53 แต่ p-value 0.07 / 0.33 / 0.47 ไม่มีนัยสำคัญ |
| **Task 3: Next-Day Even/Odd** | **Test Accuracy (%)** | **49.80%** | 49.68% (Majority) | 48.22% (CatBoost/RF, ราคาปรับปันผล) | Balanced Acc 48.95%, AUC 0.49 (เท่ากับการสุ่ม) · ใช้ราคาดิบ |
| **Task 4: Trading Simulation** | **Total Return (%)** | **+2.2%** (`t1-only`)<br>−1.4% (`current`) | **+123.6%** (Buy & Hold) | −48.2% (`t1-only`)<br>+6.0% (`t2-only`) | แพ้ Buy & Hold ทุกกฎอย่างมีนัย · ชนะโมเดลเดิมเฉพาะ `t1-only` |

---

### 🔹 รายละเอียดผลลัพธ์ราย Task

#### Task 1: ทำนายราคาปิดวันถัดไป ($Close_{t+1}$)
* **รูปแบบภาพที่ชนะบน Inner-Val:** Fold 1 = `stft`, Fold 2 = `stft`, Fold 3 = `gaf`
* **Test RMSE ราย Fold:**
  * Fold 1 (2024): CNN 1.351 บาท (Naive 1.351 บาท)
  * Fold 2 (2025): CNN 1.876 บาท (Naive 1.884 บาท)
  * Fold 3 (2026): CNN 2.720 บาท (Naive 2.744 บาท)
* **ค่าเฉลี่ย 3 Fold:** RMSE 1.982 บาท vs Naive 1.993 บาท (ดีกว่า Naive 0.011 บาท หรือ 0.6%)
* **Directional Accuracy:** 48.0% (เท่ากับการสุ่ม)

#### Task 2: ทำนายทิศทางราคาขึ้น/ลงวันถัดไป ($Close_{t+1} > Close_t$)
* **รูปแบบภาพที่ชนะบน Inner-Val:** Fold 1 = `candle`, Fold 2 = `candle`, Fold 3 = `gaf`
* **ตัวชี้วัดเฉลี่ย 3 Fold:**
  * Test Accuracy: 54.94% (Naive Majority = 52.53%)
  * Balanced Accuracy: 54.59%
  * F1-Score: 51.28% | Precision: 52.28% | Recall: 51.85%
  * ROC-AUC: 0.53 (Fold 1 = 0.58, Fold 2 = 0.55, Fold 3 = 0.44)
  * Binomial test เทียบ max(Naive, 50%): p-value = 0.07 / 0.33 / 0.47 → ไม่มีนัยสำคัญที่ระดับ 0.05 ทุก fold
* ดีกว่า Majority ใน 2 fold แรก แต่ปี 2026 AUC ต่ำกว่าสุ่ม ผลจึงยังไม่สม่ำเสมอพอจะเรียกว่ามี edge

#### Task 3: ทำนายเลขคู่/คี่ของราคาปิดจริงวันถัดไป ($\lfloor CloseRaw_{t+1} \rfloor$)
* **รูปแบบภาพที่ชนะบน Inner-Val:** Fold 1 = `candle`, Fold 2 = `gaf`, Fold 3 = `stft`
* **ตัวชี้วัดเฉลี่ย 3 Fold:**
  * Test Accuracy: 49.80% (Naive Majority = 49.68%)
  * Balanced Accuracy: 48.95%
  * ROC-AUC: 0.49 (ยืนยันคุณสมบัติ White Noise / การกระจายตัวแบบสุ่ม)
  * p-value = 0.22 / 0.96 / 0.79 → ไม่มีนัยสำคัญ
* **Label ใช้ราคาดิบ (TradingView):** ราคาตรงช่องราคา SET 100% ทุกปี และลงท้าย .50 ราว 49% / 54% / 22% ของวันในปี 2024 / 2025 / 2026 (ถ้าใช้ `round` วันเหล่านี้จะถูกนับเป็น "คู่" หมด)

#### Task 4: ผลการจำลองการเทรดจริง (Quantitative Trading Simulation)
ใช้กติกา ต้นทุน และ metric ของ `task4_trading/run.py` เดิมทุกอย่าง (import ฟังก์ชันมาใช้ตรง ๆ): Long-only, ค่าคอม 0.168% ต่อขา + ครึ่ง tick (0.50 บาท) ทุกครั้งที่เปลี่ยนสถานะ, กลยุทธ์ `current` / `t1-only` / `t2-only` / `ploy-v2` และวัดบนวัน OOS 642 วันชุดเดียวกันทั้ง CNN และโมเดลเดิม (เงินทุนเริ่ม 100,000 บาท):

| กลยุทธ์ | CNN | โมเดลเดิม | CNN vs เดิม (bootstrap) | CNN vs Buy & Hold |
|---|---:|---:|---|---|
| Buy & Hold | **+123.6%** (Sharpe 1.67) | | | |
| `current` (T1 ≥ 0.10% และ P(Up) ≥ 0.55) | −1.4% (Sharpe −0.06) | −3.5% | ไม่ต่างอย่างมีนัย | แย่กว่าอย่างมีนัย |
| `t1-only` (T1 ≥ 0.10%) | **+2.2%** (Sharpe 0.13) | −48.2% | **CNN ดีกว่าอย่างมีนัย** | แย่กว่าอย่างมีนัย |
| `t2-only` (P(Up) ≥ 0.55) | −2.0% (Sharpe −0.05) | +6.0% | ไม่ต่างอย่างมีนัย | แย่กว่าอย่างมีนัย |
| `ploy-v2` | −3.2% (Sharpe −0.32) | −3.1% | ไม่ต่างอย่างมีนัย | แย่กว่าอย่างมีนัย |

ตัวเลขเต็ม (Max DD, Exposure, รายปี) อยู่ใน [`kbank/task4_trading/README.md`](kbank/task4_trading/README.md)

---

## 7. การวิเคราะห์ผลลัพธ์และอภิปรายเชิงวิชาการ (Academic & Quant Discussion)

### 💡 1. ทำไม 2D CNN บนรูปภาพจึงไม่มี Statistical Edge เหนือ Naive Baseline?
1. **ขนาดของชุดข้อมูล (Data Scarcity):**  
   ข้อมูลราคาหุ้นรายวันของ KBANK (2021–2026) มีเพียง ~1,370 วันทำการ เมื่อแปลงเป็นภาพ 1 วันต่อ 1 ภาพ จะได้ภาพเพียง 1,303 ภาพ ซึ่งถือว่าน้อยมากเมื่อเทียบกับงาน Computer Vision ทั่วไป (เช่น CIFAR-10 มี 60,000 ภาพ, ImageNet มี 1.4 ล้านภาพ) ทำให้โมเดลเรียนรู้ได้เพียง Low-level features
2. **Inductive Bias ของ Convolutional Neural Network:**  
   CNN ถูกสร้างขึ้นโดยมีสมมติฐานหลักคือ **Spatial Translation Invariance** (หากแมวขยับไปอยู่มุมซ้ายหรือมุมขวาของภาพ มันก็ยังคงเป็นแมว) แต่ในภาพตัวแทนของข้อมูลการเงิน:
   - แกน X แทน **เวลา (Time)**
   - แกน Y แทน **ระดับราคา (Price) หรือ ความถี่ (Frequency)**  
   สัญญาณที่เลื่อนตำแหน่งในแกน Y หรือ X ย่อมมีความหมายทางเศรษฐศาสตร์และการเงินที่เปลี่ยนแปลงไปอย่างสิ้นเชิง Translation Invariance ของ CNN จึงอาจขัดกับโครงสร้างของสัญญาณราคาหุ้น
3. **พฤติกรรม Random Walk ของราคาหุ้นรายวัน:**  
   ผลการทำนายใน Task 1 พบว่าโมเดล CNN เรียนรู้ที่จะพยากรณ์ค่า Return ใกล้เคียง 0 เสมอ ทำให้ราคาพยากรณ์ $\widehat{Close}_{t+1} \approx Close_t$ ซึ่งมีพฤติกรรมเทียบเท่ากับ Naive (No-Change) Baseline

### 🔍 2. การมองเห็นและการตีความการเรียนรู้ของโมเดล (Explainability)
* **น้ำหนัก Convolutional Filters (Conv1):**  
  ฟิลเตอร์ $3 \times 3$ ของชั้นแรกทำหน้าที่ตรวจจับ Edge แนวนอน แนวตั้ง และ Diagonal Gradients ใน Spectrogram และแท่งเทียน
* **Feature Maps:**  
  หลังผ่านชั้น ReLU และ Max Pooling สัญญาณจะถูกลดความละเอียดลงและสกัดเฉพาะจุดที่มีความแปรปรวนของพลังงานความถี่สูง (High Energy Concentration) ในภาพ Spectrogram/CWT

### ⚖️ 3. ข้อจำกัดของ Task 3 (Even/Odd)
* ไฟล์ข้อมูลหลักเป็นราคา **Adjusted Close** ซึ่งปี 2024–2025 ตรงช่องราคา SET แค่ ~1% จึงเปลี่ยนมาใช้ราคาดิบ (`Close_Raw`) ทำ label และใช้ `floor` แทน `round` (ราคาลงท้าย .50 บ่อย และ `np.round` ปัด .5 ไปหาเลขคู่เสมอ)
* เลขคู่/คี่ของราคาไม่มีความหมายทางเศรษฐศาสตร์ จึงใช้เป็น **control task** ได้: ผล Balanced Accuracy 50.5% และ AUC 0.49 ตรงกับที่คาด และช่วยยืนยันว่า pipeline ไม่มี leakage (ถ้ามี leakage, Task 3 จะดีผิดปกติ)

### 📈 4. การประเมินผลกลยุทธ์การเทรดใน Task 4
* หุ้น KBANK ในช่วง OOS (2024–2026) ขึ้นต่อเนื่องจาก ~110 บาท เป็น ~250 บาท Buy & Hold จึงได้ +123.6% ซึ่งเป็นเกณฑ์ที่ชนะยากมาก
* กลยุทธ์ของ CNN ถือหุ้นแค่ 7–23% ของวัน ผลตอบแทนอยู่ระหว่าง −3.2% ถึง +2.2% แพ้ Buy & Hold อย่างมีนัยสำคัญทุกกฎ
* เทียบกับโมเดลเดิมด้วยกฎเดียวกัน มีนัยสำคัญแค่ `t1-only` (+2.2% vs −48.2%) ซึ่งมาจากโมเดลเดิมเทรดถี่ (107 ครั้ง) แล้วทายผิดบ่อย ส่วนกฎอื่นไม่ต่างกัน และ `t2-only` ของโมเดลเดิมดีกว่าด้วยซ้ำ (+6.0% vs −2.0%)
* สรุป: แม้ CNN Task 2 จะแม่นกว่า Majority เล็กน้อย แต่ไม่พอจะทำกำไรหลังหักต้นทุน และไม่มีหลักฐานว่าจับจังหวะตลาดได้ดีกว่าการถือเฉย ๆ

---

## 8. คู่มือการติดตั้งและวิธีรัน (Setup & Execution Guide)

### ⚙️ สิ่งแวดล้อมเสมือนถาวร (Permanent Virtual Environment)
เนื่องจากเครื่องระบบปฏิบัติการ macOS (Intel x86_64) มีข้อจำกัดเรื่องเวอร์ชันของ PyTorch บนสถาปัตยกรรม Intel จึงใช้ Python 3.9 ของระบบพร้อมไลบรารีที่ระบุไว้ใน [`requirements-cnn.txt`](file:///Users/timemy/Desktop/CN340/Stock%20trading/cnn/requirements-cnn.txt):

```bash
# สร้าง virtual environment ถาวร (ทำครั้งเดียว)
mkdir -p ~/.venvs
/usr/bin/python3 -m venv ~/.venvs/cn340-cnn

# ติดตั้งแพ็กเกจที่จำเป็นสำหรับ CNN
~/.venvs/cn340-cnn/bin/pip install -r cnn/requirements-cnn.txt
```

### 🚀 คำสั่งรันการทำงาน

#### 1. รัน Pipeline ทั้งหมดในคำสั่งเดียว (สร้างภาพ -> ฝึก Task 1-3 ขนานกัน -> คำนวณ Task 4)
```bash
~/.venvs/cn340-cnn/bin/python cnn/run_all.py
```
*(ใช้เวลาประมาณ 7-10 นาที โดย log การฝึกของแต่ละ task จะถูกบันทึกแยกใน `cnn/kbank/logs/`)*

#### 2. รันสร้างชุดข้อมูลรูปภาพพร้อมทดสอบ Data Leakage
```bash
~/.venvs/cn340-cnn/bin/python cnn/build_dataset.py --ticker KBANK --selfcheck
```

#### 3. รันเฉพาะ Task ที่ต้องการ
```bash
# รัน Task 1: ราคาปิดวันถัดไป
~/.venvs/cn340-cnn/bin/python cnn/kbank/task1_next_day_price/run.py

# รัน Task 2: ทิศทางราคาปิดวันถัดไป
~/.venvs/cn340-cnn/bin/python cnn/kbank/task2_next_day_direction/run.py

# รัน Task 3: เลขคู่/คี่ของราคาปิดวันถัดไป
~/.venvs/cn340-cnn/bin/python cnn/kbank/task3_next_day_evenodd/run.py

# รัน Task 4: กลยุทธ์การเทรดจำลอง
~/.venvs/cn340-cnn/bin/python cnn/kbank/task4_trading/run.py
```

#### 4. รันโหมดทดสอบแบบเร็ว (Quick Test Mode สำหรับตรวจสอบโค้ด)
```bash
CNN_QUICK=1 ~/.venvs/cn340-cnn/bin/python cnn/kbank/task1_next_day_price/run.py
```
