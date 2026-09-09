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

## ⚙️ 3. Features เฉพาะที่ใช้ใน Task 3
* **Microstructure & Orderflow:** `Spread_VWAP`, `Vol_Ratio_5D`
* **Price Range & Shadows:** `Intraday_Range`, `Norm_Intraday_Range`, `Upper_Shadow`, `Lower_Shadow`, `Shadow_Ratio`
* **Short-Term Volatility:** `Garman_Klass_Vol`, `Parkinson_Vol`, `ATR_14`, `BB_Bandwidth`
* **Price Dynamics:** `Overnight_Gap`, `Intraday_Return`, `Price_Velocity`, `RSI_14`

---

## 📊 4. ผลการทดสอบโมเดล (Benchmark Results)

### 🔹 หุ้น ADVANC (Test Set: 185 วันเทรด)
| โมเดล | Train Acc (%) | Val Acc (%) | Test Acc (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **SVM** | 62.24% | 59.89% | **58.38%** | **57.43%** | **98.06%** | **72.20%** |
| RandomForest | 67.41% | 55.49% | 56.22% | 56.11% | 98.06% | 71.38% |
| CatBoost | 61.60% | 56.04% | 55.68% | 55.68% | 100.0% | 71.53% |
| LogisticRegression | 55.27% | 55.49% | 55.68% | 55.87% | 97.09% | 70.92% |
| ANN (MLP) | 64.87% | 57.14% | 53.51% | 56.30% | 73.79% | 63.87% |
| *Naive (Majority - Even)* | *-* | *-* | *55.68%* | *-* | *-* | *-* |

### 🔹 หุ้น KBANK (Test Set: 185 วันเทรด)
| โมเดล | Train Acc (%) | Val Acc (%) | Test Acc (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **CatBoost** | 61.92% | 49.45% | **55.68%** | **57.14%** | **81.55%** | **65.55%** |
| LogisticRegression | 54.96% | 46.70% | 55.68% | 56.00% | 95.15% | 70.50% |
| RandomForest | 66.98% | 48.90% | 50.27% | 53.59% | 79.61% | 64.06% |
| XGBoost / HistGB | 67.62% | 53.85% | 49.19% | 53.54% | 66.02% | 59.13% |
| ANN (MLP) | 60.44% | 56.04% | 48.65% | 53.64% | 57.28% | 55.40% |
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


