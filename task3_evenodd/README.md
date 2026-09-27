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
[ข้อมูลเต็ม 2021-2026: 1,375 วันเทรด]
  │
  ├─ Fold 1: Train 2021-2023 (~705 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery / Inflation Shock]
  ├─ Fold 2: Train 2022-2024 (~727 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (~728 วัน)  ──► Test OOS: 2026 (165 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลาทดสอบ Out-of-Sample ต่อเนื่อง: 650 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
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

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 650 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 LogisticRegression | **56.38%** | **67.48%** | 53.92% | 90.16% | 50.21% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 XGBoost | **55.37%** | **67.66%** | 59.16% | 79.02% | 59.09% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 CatBoost | **49.70%** | **61.40%** | 51.97% | 75.00% | 53.33% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **53.82 ± 3.60%** | **65.51%** | **55.02%** | **81.39%** | **54.21%** |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 650 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 SVM | **44.44%** | **49.81%** | 36.02% | 80.72% | 34.16% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 LogisticRegression | **46.69%** | **22.75%** | 50.00% | 14.73% | 46.69% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 ANN | **45.45%** | **48.28%** | 51.22% | 45.65% | 44.24% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **45.53 ± 1.13%** | **40.28%** | **45.75%** | **47.03%** | **41.70%** |

> ⚠️ **หมายเหตุสำคัญด้านความถูกต้องของตลาด (Market Validity Note):** เนื่องจาก Target ถูกคำนวณจากราคาที่ถูกปรับปัจจัยเงินปันผล (`round(Close) % 2`) จึงไม่ได้สะท้อนราคา Tick ซื้อขายจริงบนกระดาน SET ผลการทดสอบของโมดูลนี้จึงไม่มีความหมายเชิงตลาดจริง (No Real Market Meaning) และถูกใช้เพื่อการศึกษาโครงสร้างโมเดลเท่านั้น ระบบเทรดจริงจึงไม่นำสัญญาณนี้มาใช้เปิดออเดอร์

---

## 🎲 5. Diagnostic Error Analysis & Selective Parity
การทดสอบบน OOS 650 วัน ยืนยันสัจธรรมทางเศรษฐศาสตร์การเงินว่า ในระดับเศษสตางค์ (Microstructure Tick) ช่วง ATC มีความเป็น Random Walk สูงมาก:

### กลยุทธ์ Selective Parity (Confidence Threshold Filtering):
* เมื่อใช้เกณฑ์กรองความมั่นใจ Confidence $\ge$ 56%:
  * **KBANK:** F1-Score ดีดตัวขึ้นจาก 45.62% เป็น **54.71%** โดยคัดวันที่มีความผันผวนสุ่มไร้สาระ (Noise Days) ออกถึง 361 วัน (55.5%)

### พฤติกรรมตามปฏิทิน (Calendar & Seasonal Effects):
* **Month-End Institutional Window Dressing (วันที่ $\ge$ 25):**
  * หุ้น **ADVANC** มี Parity Accuracy ในช่วงสิ้นเดือนสูงถึง **58.87%** (เทียบกับวันปกติ 48.33%) สะท้อนว่าแรงซื้อปิดพอร์ตของสถาบันทำให้ราคาปิดกระจุกตัวอย่างมีแบบแผน
* **Dividend XD Anomaly:**
  * ฤดูกาล XD บิดเบือนระดับเศษทศนิยม ทำให้ความแม่นยำลดลงเป็นสาเหตุหลักใน 44.7% ของวันที่ทำนายผิด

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
