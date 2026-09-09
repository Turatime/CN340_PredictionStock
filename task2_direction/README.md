# 📊 Task 2: ทำนายทิศทางราคาปิด (Direction Classification Up/Down)
> **เป้าหมาย:** ทำนายทิศทางการเคลื่อนไหวของราคาปิดวันพรุ่งนี้ ($P_{16:30}$) ของหุ้น **ADVANC** และ **KBANK** เทียบกับราคาปิดเมื่อวาน ว่าจะ **ขึ้น (1 - Up)** หรือ **ลง/เสมอ (0 - Down)**

---

## 🎯 1. รายละเอียดของโจทย์ (Task Formulation)
* **ประเภทโมเดล:** Binary Classification (การจำแนกประเภท 2 กลุ่ม)
* **ตัวแปรเป้าหมาย ($Y$):**
  $$Y_{\text{Direction}} = \begin{cases} 1 & \text{ถ้า } P_{t} > P_{t-1} \text{ (ราคาปิดขึ้น)} \\ 0 & \text{ถ้า } P_{t} \le P_{t-1} \text{ (ราคาปิดลงหรือเท่าเดิม)} \end{cases}$$
* **มาตรวัดความแม่นยำ:**
  * **Accuracy (%)**, **Precision (%)**, **Recall (%)**, **F1-Score (%)**
  * เปรียบเทียบกับ Naive Baselines (Random 50/50, Majority Class)

---

## 🛡️ 2. การป้องกัน Data Leakage & Overfitting
* **การแบ่งชุดข้อมูลตามลำดับเวลา (Time Series Split):**
  * **Train Set:** 2021-01-01 ถึง 2024-12-31 (968 วัน)
  * **Validation Set:** 2025-01-01 ถึง 2025-10-31 (202 วัน) — ใช้คัดเลือกโมเดลและจูน Hyperparameters
  * **Test Set:** 2025-11-01 ถึง 2026-08-31 (205 วัน) — ทดสอบ Out-of-Sample จริง
* **Zero Data Leakage:**
  * Features ทั้งหมดดึงเฉพาะข้อมูลที่มี ณ เวลา 16:00 น. และข้อมูลในอดีตเท่านั้น
  * `StandardScaler` ทำการ `fit` บนข้อมูลในอดีต (Train / Train+Val) เท่านั้น ไม่แตะ Test Set
* **Overfitting Inspection:**
  * ตรวจสอบผลต่างระหว่าง Train Accuracy และ Validation Accuracy พร้อมคุม Regularization ในโมเดล

---

## ⚙️ 3. Features เฉพาะที่ใช้ใน Task 2
* **Momentum Oscillators:** `Stoch_K`, `Stoch_D`, `CCI_20`, `RSI_14`, `MACD_Hist`
* **Price Velocity & Trend:** `Price_Velocity`, `ROC_1D`, `ROC_3D`, `ROC_5D`, `Dist_EMA5`, `Dist_EMA10`
* **Candlestick Price Action:** `Upper_Shadow`, `Lower_Shadow`, `Shadow_Ratio`
* **Intraday & Microstructure:** `Overnight_Gap`, `Intraday_Return`, `Spread_VWAP`, `Vol_Ratio_5D`

---

## 📊 4. ผลการทดสอบโมเดล (Benchmark Results)

### 🔹 หุ้น ADVANC (Test Set: 185 วันเทรด)
| โมเดล | Train Acc (%) | Val Acc (%) | Test Acc (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **RandomForest** | 78.16% | 61.54% | **67.57%** | **65.33%** | **55.06%** | **60.18%** |
| SVM | 72.47% | 57.69% | 65.95% | 73.17% | 36.59% | 48.78% |
| StackingEnsemble | 79.11% | 60.44% | 65.41% | 65.00% | 47.56% | 54.93% |
| XGBoost / HistGB | 77.43% | 59.34% | 64.86% | 63.08% | 50.00% | 55.78% |
| LogisticRegression | 69.41% | 58.79% | 63.78% | 61.19% | 50.00% | 55.03% |
| CatBoost | 80.49% | 59.89% | 63.24% | 61.29% | 46.34% | 52.78% |
| ANN (MLP) | 71.94% | 58.79% | 62.16% | 60.00% | 43.90% | 50.70% |
| *Naive (Majority - Down)* | *-* | *-* | *55.68%* | *-* | *-* | *-* |

### 🔹 หุ้น KBANK (Test Set: 185 วันเทรด)
| โมเดล | Train Acc (%) | Val Acc (%) | Test Acc (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **RandomForest** | 88.29% | 68.13% | **69.73%** | **74.19%** | **54.12%** | **61.22%** |
| CatBoost | 82.49% | 68.13% | 68.65% | 74.55% | 48.24% | 58.57% |
| StackingEnsemble | 84.07% | 67.58% | 67.03% | 73.08% | 44.71% | 55.47% |
| ANN (MLP) | 75.11% | 65.93% | 67.03% | 72.22% | 45.88% | 56.12% |
| LogisticRegression | 72.89% | 64.84% | 66.49% | 72.55% | 43.53% | 54.41% |
| *Naive (Majority - Down)* | *-* | *-* | *54.05%* | *-* | *-* | *-* |

---

## 🖼️ 5. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Confusion Matrix & Win Rate Report:**
  * [ADVANC Confusion Matrix](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/ADVANC_cm_direction.png)
  * [KBANK Confusion Matrix](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/KBANK_cm_direction.png)
* **All Influential Features Ranked (โชว์ฟีเจอร์ทั้งหมด):**
  * [ADVANC Feature Importance](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/ADVANC_feature_importance_direction.png)
  * [KBANK Feature Importance](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/KBANK_feature_importance_direction.png)
* **Model Comparison Benchmark:**
  * [ADVANC Model Comparison](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/ADVANC_model_comparison.png)
  * [KBANK Model Comparison](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/KBANK_model_comparison.png)

* **Feature Selection Efficiency Curves (SFS vs SBE):**
  * [ADVANC Feature Selection Efficiency](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/ADVANC_feature_selection_efficiency.png)
  * [KBANK Feature Selection Efficiency](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/KBANK_feature_selection_efficiency.png)
* **Feature Noise & Redundancy Audit (MI + Leave-One-Out Δ Val Acc %):**
  * [ADVANC Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/ADVANC_feature_noise_audit.png)
  * [KBANK Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/KBANK_feature_noise_audit.png)

---

## 🚀 6. วิธีรันคำสั่ง
```bash
# รัน Train, Validation, Test และสร้างภาพวิเคราะห์ทั้งหมด
python run.py

# รัน Forward Selection & Backward Elimination วิเคราะห์ Features Efficiency
python run_feature_selection.py

# รัน Feature Noise Diagnostic & สร้างกราฟวินิจฉัย Mutual Information + Leave-One-Out Test
python audit_feature_noise.py

# รัน Diagnostic Error Analysis & Selective Trading (Confidence Filtering & Calendar Effects)
python analyze_backtest_errors.py
```

---

## 💎 7. Selective Trading & Diagnostic Error Analysis (`analyze_backtest_errors.py`)
1. **Selective Trading Strategy (Confidence Threshold Filtering):**
   * กรองวันไซด์เวย์ไร้ทิศทาง (Chop Days) โดยไม่เปิดสถานะหากความน่าจะเป็นอยู่ช่วง $0.40 < P < 0.60$
   * เปิด **LONG (BUY)** เมื่อ $P(\text{Up}) \ge 0.60$ และ **SHORT (SELL)** เมื่อ $P(\text{Up}) \le 0.40$
   * **ผลลัพธ์เชิงประจักษ์:**
     * **ADVANC:** Win Rate พุ่งจาก 65.95% สู่ **73.44%** 🚀 (เมื่อ Confidence $\ge 60\%$, เทรด 128 วัน กรองทิ้ง 56 วัน)
     * **KBANK:** Win Rate พุ่งจาก 68.65% สู่ **73.98%** 🚀 (เมื่อ Confidence $\ge 65\%$, เทรด 123 วัน กรองทิ้ง 61 วัน)
2. **Calendar Anomalies & Dividend Effects:**
   * **Dividend Season (XD Period ก.พ.-เม.ย., ส.ค.-ก.ย.):** Win Rate สูงถึง **73.42% – 75.95%** จากแรงเก็งกำไรและปันผล Drift
   * **Monday Effect (Sentiment Reset):** Win Rate สูงถึง **75.68% – 78.38%**
   * **Friday Risk-off:** สถาบันขายลดความเสี่ยงก่อนวันหยุดเสาร์-อาทิตย์ Win Rate อยู่ที่ **62.16% – 70.27%**
   * **Month-End Window Dressing:** ความผันผวนสูงขึ้น ส่งผลให้ Win Rate ในวันสิ้นเดือนลดลงเหลือ ~53.85% – 58.97% เทียบกับวันปกติ 67.81% – 72.60%
3. **Diagnostic Error Classification:**
   * จำแนกสาเหตุของการทายผิดพลาดรายวัน: Sideways Noise (47.6% - 60.3%), Reversal Gap ช่วงปิดตลาด 16:00-16:30 น. (14.3% - 24.1%), และ High Volatility Spillover พร้อมบันทึกไฟล์รายงาน `backtest/error_analysis_{TICKER}.csv`


