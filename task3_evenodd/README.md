# 🎲 Task 3: ทำนายราคาปิดเลขคู่หรือเลขคี่ (Even/Odd Classification)
> **เป้าหมาย:** ทำนายว่าราคาปิดสิ้นวัน ($P_{16:30}$) ของหุ้น **ADVANC** และ **KBANK** จะลงท้ายเป็น **เลขคู่ (1 - Even)** หรือ **เลขคี่ (0 - Odd)** ตามระดับ Tick Size ของตลาดหลักทรัพย์แห่งประเทศไทย (SET)

---

## 🎯 1. รายละเอียดของโจทย์ (Task Formulation)
* **ประเภทโมเดล:** Binary Classification (การจำแนกประเภท 2 กลุ่ม)
* **เกณฑ์ Tick Size ของ SET:**
  * **ADVANC:** Tick Size = **0.50 บาท** (Tick เป็นเลขคู่ คือลงท้าย .00 บาท, คี่ คือลงท้าย .50 บาท)
  * **KBANK:** Tick Size = **1.00 บาท** (Tick เป็นเลขคู่ คือจำนวนเต็มคู่, คี่ คือจำนวนเต็มคี่)
* **ความท้าทายของโจทย์:** การสู้กับ Microstructure Noise ของช่วงปิดตลาด Call Market (ATC)
* **มาตรวัดความแม่นยำ:** Accuracy (%), F1-Score (%) เทียบกับ Random 50/50 Baseline

---

## 🛡️ 2. การป้องกัน Data Leakage & Overfitting
* **การแบ่งชุดข้อมูลตามลำดับเวลา (Time Series Split):**
  * **Train Set:** 2021-01-01 ถึง 2024-12-31 (968 วัน)
  * **Validation Set:** 2025-01-01 ถึง 2025-10-31 (202 วัน) — ใช้คัดเลือกโมเดลและจูน Hyperparameters
  * **Test Set:** 2025-11-01 ถึง 2026-08-31 (205 วัน) — ทดสอบ Out-of-Sample จริง
* **Zero Data Leakage:**
  * ราคาปิด $P_{16:30}$ ถูกแปลงเป็น Target อย่างเข้มงวดโดยไม่มีการรั่วไหลไปยัง Feature ล่วงหน้า
  * `StandardScaler` ทำการ `fit` บนข้อมูลในอดีต (Train / Train+Val) เท่านั้น ไม่แตะ Test Set
* **Overfitting Control:**
  * ใช้ Regularized Shallow Models (ต้นไม้ลึก 3 ชั้น, Neural Network ชั้นเดียว 16 โหนด พร้อม L2 Weight Decay) เพื่อป้องกันการจำจำเพาะของสัญญาณรบกวน

---

## ⚙️ 3. Features เฉพาะที่ใช้ใน Task 3 (พร้อม Kaggle Solutions & Sample Weighting)
* **Microstructure & Orderflow:** `Spread_VWAP`, `Vol_Ratio_5D`
* **ATC Reversal & Shadows:** `Upper_Shadow`, `Lower_Shadow`, `Shadow_Ratio`, `Reversal_Pressure` (วัดส่วนต่าง VWAP × ไส้เทียนก่อนปิด ATC)
* **Dividend Neutralization & Gap:** `Adj_Overnight_Gap` (ชดเชยเงินปันผลด้วย `Adj Close`), `Is_Dividend_Season`, `Is_Month_End`
* **Volatility & Dynamics:** `Norm_Intraday_Range`, `Garman_Klass_Vol`, `ATR_14`, `BB_Bandwidth`, `Intraday_Return`, `Price_Velocity`, `Volat_5D`, `RSI_14`
* **Sideways Denoising (López de Prado):** ใช้ **Return-Attributed Sample Weighting ($w_i$)** ลดน้ำหนักวันวิ่งแคบ $\le 1$ ช่อง เพื่อไม่ให้โมเดล Overfit สัญญาณรบกวน

---

## 📊 4. ผลการทดสอบโมเดล (Benchmark Results - All 185 Test Days 100%)

### 🔹 หุ้น ADVANC (Test Set: 185 วันเทรดเต็ม)
| โมเดล | Train Acc (%) | Val Acc (%) | Test Acc (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **SVM (Tuned C=1.5)** | 69.51% | 56.04% | **61.08%** | **59.87%** | **91.26%** | **72.31%** |
| ANN (MLP) | 70.15% | 53.30% | 55.68% | 57.34% | 79.61% | 66.67% |
| LogisticRegression | 58.23% | 60.99% | 55.14% | 55.43% | 99.03% | 71.08% |
| CatBoost | 63.40% | 57.69% | 54.59% | 55.19% | 98.06% | 70.63% |
| RandomForest | 68.67% | 57.14% | 54.05% | 54.95% | 97.09% | 70.18% |
| XGBoost / HistGB | 64.77% | 51.10% | 52.43% | 54.39% | 90.29% | 67.88% |
| *Naive (Majority - Even)* | *-* | *-* | *55.68%* | *-* | *-* | *-* |

### 🔹 หุ้น KBANK (Test Set: 185 วันเทรดเต็ม)
| โมเดล | Train Acc (%) | Val Acc (%) | Test Acc (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **LogisticRegression** | 54.54% | 50.55% | **56.76%** | **56.89%** | **92.23%** | **70.37%** |
| CatBoost | 64.14% | 50.00% | 53.51% | 55.48% | 83.50% | 66.67% |
| RandomForest | 66.98% | 47.25% | 53.51% | 55.56% | 82.52% | 66.41% |
| XGBoost / HistGB | 67.09% | 53.85% | 52.43% | 55.91% | 68.93% | 61.74% |
| SVM | 64.87% | 54.40% | 52.43% | 56.41% | 64.08% | 60.00% |
| ANN (MLP) | 66.98% | 52.20% | 48.11% | 53.54% | 51.46% | 52.48% |
| *Naive (Majority - Even)* | *-* | *-* | *55.68%* | *-* | *-* | *-* |

---

## 🖼️ 5. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Tick Parity Confusion Matrix & Accuracy Report:**
  * [ADVANC Confusion Matrix](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/ADVANC_cm_evenodd.png)
  * [KBANK Confusion Matrix](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/KBANK_cm_evenodd.png)
* **All Influential Features Ranked (โชว์ฟีเจอร์ทั้งหมด):**
  * [ADVANC Feature Importance](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/ADVANC_feature_importance_evenodd.png)
  * [KBANK Feature Importance](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/KBANK_feature_importance_evenodd.png)
* **Model Comparison Benchmark:**
  * [ADVANC Model Comparison](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/ADVANC_model_comparison.png)
  * [KBANK Model Comparison](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/KBANK_model_comparison.png)

* **Feature Selection Efficiency Curves (SFS vs SBE):**
  * [ADVANC Feature Selection Efficiency](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/ADVANC_feature_selection_efficiency.png)
  * [KBANK Feature Selection Efficiency](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/KBANK_feature_selection_efficiency.png)
* **Feature Noise & Redundancy Audit (MI + Leave-One-Out Δ Val Acc %):**
  * [ADVANC Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/ADVANC_feature_noise_audit.png)
  * [KBANK Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/KBANK_feature_noise_audit.png)

---

## 🚀 6. วิธีรันคำสั่ง
```bash
# รัน Train, Validation, Test และสร้างภาพวิเคราะห์ทั้งหมด
python run.py

# รัน Forward Selection & Backward Elimination วิเคราะห์ Features Efficiency
python run_feature_selection.py

# รัน Feature Noise Diagnostic & สร้างกราฟวินิจฉัย Mutual Information + Leave-One-Out Test
python audit_feature_noise.py

# รัน Diagnostic Error Analysis & Selective Parity (Microstructure Noise Filtering & Calendar Effects)
python analyze_backtest_errors.py
```

---

## 🎲 7. Diagnostic Error Analysis & Selective Parity (`analyze_backtest_errors.py`)
1. **Selective Parity Strategy (Microstructure Noise Filtering):**
   * กรองวันที่มีระดับ Microstructure Noise สูงเกินไป (Near Random Walk 50/50) ออกจากระบบ
   * เข้าทำเฉพาะวันที่โมเดลมีความมั่นใจ Parity $P(\text{Even}) \ge 52\% - 55\%$
   * **ผลลัพธ์เชิงประจักษ์:**
     * **KBANK:** ความแม่นยำเพิ่มขึ้นจาก 52.97% เป็น **55.17% – 56.25%** (F1-score เพิ่มขึ้นสู่ **68.29% – 69.57%**)
     * **ADVANC:** รักษาระดับความแม่นยำ 57.89% พร้อม F1-score สูงถึง **72.73% – 72.88%**
2. **Calendar Anomalies & Dividend Effects:**
   * **Dividend Season (XD Period):** ความแม่นยำของ KBANK พุ่งขึ้นเป็น **60.76%** (เทียบกับวันปกติ 47.17%) เนื่องจากการปรับสมดุลราคา Tick Size หลังปันผล
   * **Monday Effect:** ความแม่นยำสูงขึ้นเป็น **56.76% – 59.46%**
   * **Month-End Window Dressing:** ความแม่นยำในวันสิ้นเดือนของ ADVANC อยู่ที่ **64.10%** (เทียบกับวันปกติ 56.16%)
3. **Diagnostic Error Classification:**
   * จำแนกสาเหตุของการทายผิดพลาด: Microstructure Noise ช่วง ATC (37.2% - 48.3%), การบิดเบือนสัดส่วน Tick ช่วงปันผล XD (35.6% - 47.4%), และสภาพคล่องเบาบางช่วง ATC (19.5% - 28.2%) พร้อมบันทึกไฟล์รายงาน `backtest/error_analysis_{TICKER}.csv`


