# 🎲 Task 3: ทำนายราคาปิดเลขคู่หรือเลขคี่ (Even/Odd Classification)
> **เป้าหมาย:** ทำนายว่าราคาปิดสิ้นวัน ($P_{16:30}$) ของหุ้น **ADVANC** และ **KBANK** จะลงท้ายเป็น **เลขคู่ (1 - Even)** หรือ **เลขคี่ (0 - Odd)** ตามระดับ Tick Size ของตลาดหลักทรัพย์แห่งประเทศไทย (SET)

---

## 🎯 1. รายละเอียดของโจทย์ (Task Formulation)
* **ประเภทโมเดล:** Binary Classification (การจำแนกประเภท 2 กลุ่ม)
* **เกณฑ์ Tick Size ของ SET:**
  * **ADVANC:** Tick Size = **0.50 บาท** (Tick เป็นเลขคู่ คือลงท้าย .00 บาท, คี่ คือลงท้าย .50 บาท)
  * **KBANK:** Tick Size = **1.00 บาท** (Tick เป็นเลขคู่ คือจำนวนเต็มคู่, คี่ คือจำนวนเต็มคี่)
* **ความท้าทายของโจทย์:** การสู้กับ Microstructure Noise ของช่วงปิดตลาด Call Market (ATC) ซึ่งตามทฤษฎี Financial Econometrics พฤติกรรมการจับคู่คำสั่งซื้อขายในช่วงท้ายจะเข้าใกล้ Random Walk (50/50)
* **มาตรวัดความแม่นยำ:** Accuracy (%), Precision (%), Recall (%), F1-Score (%) เทียบกับ Random 50/50 และ Naive Majority

---

## 🛡️ 2. สถาปัตยกรรม Walk-Forward Validation & การป้องกัน Data Leakage
โมเดลได้รับการปรับปรุงเป็น **3-Fold Rolling Window Walk-Forward Validation (WFV)**:

```
[ข้อมูลเต็ม 2021-2026: 1,368 วันเทรด]
  │
  ├─ Fold 1: Train 2021-2023 (~700 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery / Inflation Shock]
  ├─ Fold 2: Train 2022-2024 (~722 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (~723 วัน)  ──► Test OOS: 2026 (158 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลาทดสอบ Out-of-Sample ต่อเนื่อง: 643 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
```

### กลไกป้องกัน Data Leakage และ Look-ahead Bias:
1. **Model Selection via Inner Validation:**
   * ในแต่ละ Fold แบ่งชุด Train (~725 วัน) เป็น Inner Train (80%) และ Inner Val (20%)
   * คัดเลือก Winner Model จากผลลัพธ์บน Inner Val เท่านั้น
   * Retrain Winner Model บน Full Train Window ก่อนนำไป Predict บนชุด Test Fold นั้นเพียง **ครั้งเดียว**
2. **Causal Indicator Pre-computation:**
   * ตัวชี้วัดคำนวณแบบ Causal บน Full Series ก่อนแบ่งตาม Date Boundaries จึงไม่มีการเสียแถว Warmup ในช่วงต้นปีของ Test Set
3. **Regularization Against Noise:**
   * ใช้ Regularized Models ตื้น (Depth 3, L2 weight decay) เพื่อป้องกันการจดจำสัญญาณรบกวนช่วง ATC

---

## ⚙️ 3. Features เฉพาะที่ใช้ใน Task 3
> **ฟีเจอร์ที่ใช้จริงหลังคัดเลือก** (จาก [`feature_selection/select_features.py`](../feature_selection/select_features.py), รายละเอียดใน [`FEATURE_SELECTION_REPORT.md`](../FEATURE_SELECTION_REPORT.md)):
> * **ADVANC (5 ตัว):** `Upper_Shadow`, `Adj_Overnight_Gap`, `Price_Velocity`, `BB_Bandwidth`, `Is_Dividend_Season`
> * **KBANK (4 ตัว):** `Spread_VWAP`, `Vol_Ratio_5D`, `Adj_Overnight_Gap`, `Reversal_Pressure`

**Candidate Features ทั้งหมดก่อนคัดเลือก:**

* **Microstructure & Orderflow:** `Spread_VWAP`, `Vol_Ratio_5D`
* **ATC Reversal & Shadows:** `Upper_Shadow`, `Lower_Shadow`, `Shadow_Ratio`, `Reversal_Pressure` (ส่วนต่าง VWAP × ไส้เทียนก่อนปิด ATC)
* **Dividend Neutralization & Gap:** `Adj_Overnight_Gap` (ชดเชยเงินปันผลด้วย `Adj Close`), `Is_Dividend_Season`, `Is_Month_End`
* **Volatility & Dynamics:** `Norm_Intraday_Range`, `Garman_Klass_Vol`, `ATR_14`, `BB_Bandwidth`, `Intraday_Return`, `Price_Velocity`, `Volat_5D`, `RSI_14`

---

## 📊 4. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

> ข้อมูลปี 2024 เดิมมีแท่งค้างจาก Yahoo (Volume = 0, ราคาเท่าวันก่อน) KBANK 75 วัน / ADVANC 54 วัน ซ่อมด้วยราคาจริงจาก TradingView แล้ว (`data/fill_stale_bars.py`) และลบวันหยุด SET 7 วันในปี 2026 ตัวเลขด้านล่างเทรนใหม่บนข้อมูลที่ซ่อมแล้ว

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 643 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 XGBoost | **51.03%** | **59.11%** | 51.19% | 69.92% | 50.62% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 CatBoost | **57.02%** | **69.41%** | 60.20% | 81.94% | 59.50% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 SVM | **48.73%** | **53.71%** | 51.65% | 55.95% | 53.16% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **52.26 ± 4.28%** | **60.74%** | **54.35%** | **69.27%** | **54.43%** |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 643 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 SVM | **45.27%** | **55.22%** | 41.41% | 82.83% | 40.74% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 ANN | **48.35%** | **41.86%** | 51.72% | 35.16% | 52.89% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 ANN | **49.37%** | **56.99%** | 53.54% | 60.92% | 55.06% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **47.66 ± 2.13%** | **51.36%** | **48.89%** | **59.63%** | **49.57%** |

> ⚠️ **หมายเหตุสำคัญด้านความถูกต้องของตลาด (Market Validity Note):** เนื่องจาก Target ถูกคำนวณจากราคาที่ถูกปรับปัจจัยเงินปันผล (`round(Close) % 2`) จึงไม่ได้สะท้อนราคา Tick ซื้อขายจริงบนกระดาน SET ผลการทดสอบของโมดูลนี้จึงไม่มีความหมายเชิงตลาดจริง (No Real Market Meaning) และถูกใช้เพื่อการศึกษาโครงสร้างโมเดลเท่านั้น ระบบเทรดจริงจึงไม่นำสัญญาณนี้มาใช้เปิดออเดอร์

---

## 🎲 5. Diagnostic Error Analysis & Selective Parity
การทดสอบบน OOS 643 วัน ยืนยันสัจธรรมทางเศรษฐศาสตร์การเงินว่า ในระดับเศษสตางค์ (Microstructure Tick) ช่วง ATC มีความเป็น Random Walk สูงมาก:

### กลยุทธ์ Selective Parity (Confidence Threshold Filtering):

จำลองเทรดตามสัญญาณคู่/คี่ (ใช้ดูว่าต้นทุนกินแค่ไหน ไม่ได้ใช้เทรดจริง)

**ADVANC** (643 วัน)

| เกณฑ์ | เทรด | ข้าม | Win Rate | Net Return | Max DD | ค่าคอม+Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All Days (>= 50%) | 643 | 0 | 52.72% | -98.30% | -98.27% | 437,756 ฿ |
| Confidence >= 52% | 564 | 79 | 52.30% | -97.32% | -97.28% | 383,972 ฿ |
| Confidence >= 54% | 484 | 159 | 52.89% | -95.26% | -95.19% | 329,508 ฿ |
| Confidence >= 56% | 392 | 251 | 52.55% | -91.76% | -91.65% | 266,874 ฿ |

**KBANK** (643 วัน)

| เกณฑ์ | เทรด | ข้าม | Win Rate | Net Return | Max DD | ค่าคอม+Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All Days (>= 50%) | 643 | 0 | 47.43% | -99.24% | -99.25% | 449,484 ฿ |
| Confidence >= 52% | 527 | 116 | 47.06% | -98.23% | -98.25% | 368,395 ฿ |
| Confidence >= 54% | 412 | 231 | 45.39% | -96.29% | -96.35% | 288,005 ฿ |
| Confidence >= 56% | 334 | 309 | 44.31% | -93.56% | -93.62% | 233,480 ฿ |

### พฤติกรรมตามปฏิทิน (Calendar & Seasonal Effects):
* **Month-End Institutional Window Dressing (วันที่ $\ge$ 25):**
  * หลังซ่อมข้อมูล ผลสิ้นเดือนไม่ได้ต่างจากวันปกติแล้ว: ADVANC 51.08% vs 53.17% · KBANK 48.92% vs 47.02% (ข้อสรุปเดิมเรื่องแรงซื้อสถาบันช่วงสิ้นเดือนจึงไม่มีหลักฐานรองรับ)
* **Dividend XD Anomaly:**
  * ฤดูกาล XD เป็นสาเหตุใน 44.1% (ADVANC) / 43.8% (KBANK) ของวันที่ทำนายผิด · ความแม่นยำช่วง XD vs วันปกติ: ADVANC 51.97% vs 53.30% · KBANK 46.95% vs 47.80%

---

## 🖼️ 6. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Tick Parity Confusion Matrix & Accuracy Report:**
  * [ADVANC Confusion Matrix](plots/ADVANC_cm_evenodd.png)
  * [KBANK Confusion Matrix](plots/KBANK_cm_evenodd.png)
* **Model Benchmark Comparison Across Folds:**
  * [ADVANC Model Comparison](plots/ADVANC_model_comparison.png)
  * [KBANK Model Comparison](plots/KBANK_model_comparison.png)
* **RFE Feature Importance Trajectory:**
  * [ADVANC RFE Efficiency](plots/ADVANC_rfe_importance_efficiency.png)
  * [KBANK RFE Efficiency](plots/KBANK_rfe_importance_efficiency.png)

---

## 🚀 7. วิธีรันคำสั่ง
```bash
# รัน 3-Fold Rolling Walk-Forward Pipeline ครบทั้ง 2 หุ้น
python run.py
```
