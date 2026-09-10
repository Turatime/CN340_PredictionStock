# 📈 Task 1: ทำนายราคาปิดจริงของหุ้น (Exact Price Regression)
> **เป้าหมาย:** ทำนายราคาปิดจริง ($P_{16:30}$) ของหุ้น **ADVANC** และ **KBANK** ณ เวลา 16:00 น. ก่อนตลาดปิด

---

## 🎯 1. รายละเอียดของโจทย์ (Task Formulation)
* **ประเภทโมเดล:** Regression (การวิเคราะห์การถดถอย)
* **กลยุทธ์ทำนาย:** แปลงการทำนายราคาตรง ๆ เป็น **การทำนายเปอร์เซ็นต์ผลตอบแทนประจำวัน ($\Delta P\%$)** เทียบกับราคาปิดเมื่อวาน เพื่อป้องกันปัญหา Trend / Non-stationarity
$$\hat{P}_{\text{today}} = P_{\text{yesterday}} \times (1 + \hat{\Delta P\%})$$
* **มาตรวัดความแม่นยำ:** 
  * **RMSE** (Root Mean Squared Error)
  * **MAE** (Mean Absolute Error - ค่าความคลาดเคลื่อนเฉลี่ยเป็นบาท)
  * **Error %** ($\frac{\text{MAE}}{\bar{P}} \times 100$)

---

## 🛡️ 2. การป้องกัน Data Leakage & Overfitting
* **การแบ่งชุดข้อมูลตามลำดับเวลา (Time Series Split):**
  * **Train Set:** 2021-01-01 ถึง 2024-12-31 (968 วัน)
  * **Validation Set:** 2025-01-01 ถึง 2025-10-31 (202 วัน) — ใช้คัดเลือกโมเดลและจูน Hyperparameters
  * **Test Set:** 2025-11-01 ถึง 2026-08-31 (205 วัน) — ทดสอบ Out-of-Sample จริง
* **Zero Data Leakage:**
  * สัญญาณและ Feature ทั้งหมดดึงเฉพาะข้อมูลที่มี ณ เวลา 16:00 น. หรือราคาปิดวันก่อน (`Close.shift(1)`)
  * `StandardScaler` ทำการ `fit` บนข้อมูลในอดีต (Train หรือ Train+Val) เท่านั้น **ไม่มีการแตะ Test Set ก่อนทำนายเด็ดขาด**
* **Overfitting Inspection:**
  * เปรียบเทียบผลระหว่าง Train RMSE, Validation RMSE และ Test RMSE อย่างโปร่งใส Error % อยู่ในเกณฑ์ต่ำมาก (~0.8% - 0.9%) ยืนยันว่าโมเดลไม่ Overfit

---

## ⚙️ 3. Features เฉพาะที่ใช้ใน Task 1
* **Trend:** `Dist_EMA5`, `Dist_EMA10`, `Dist_EMA20`, `EMA_Cross_5_20`
* **Volatility:** `BB_PercentB`, `BB_Bandwidth`, `Volat_5D`, `Volat_20D`, `ATR_14`, `Norm_Intraday_Range`
* **Momentum & Lags:** `Lag1_Return`, `Lag2_Return`, `Lag3_Return`, `ROC_1D`, `ROC_3D`
* **Microstructure & Kaggle Optiver Dynamics:** `Overnight_Gap`, `Intraday_Return`, `Price_Velocity`, `Spread_VWAP`, `Vol_Ratio_5D`, `Market_Urgency`, `Vol_Regime_Ratio`, `Price_Acceleration`, `VWAP_Slope`

---

## 📊 4. ผลการทดสอบโมเดล (Benchmark Results)

### 🔹 หุ้น ADVANC (Test Set: 178 วันเทรด หลังตัด Warm-up บริสุทธิ์ 100%)
| โมเดล | Train RMSE | Val RMSE | Test RMSE | Test MAE (บาท) | Error (%) | Dir F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **RandomForest (Optiver Enhanced)** | 1.58 | 3.43 | **3.97** | **2.94** | **0.85%** | **59.39%** |
| XGBoost / HistGB | 1.65 | 3.34 | 4.15 | 3.10 | 0.90% | 58.43% |
| CatBoost | 1.62 | 3.31 | 4.18 | 3.15 | 0.91% | 57.80% |
| Ridge | 1.85 | 3.28 | 4.20 | 3.16 | 0.92% | 56.99% |
| SVM | 1.38 | 3.97 | 4.89 | 3.61 | 1.05% | 53.89% |
| ANN (MLP) | 2.31 | 3.92 | 5.15 | 3.77 | 1.10% | 61.17% |
| *Naive (No-Change Baseline)* | *-* | *-* | *4.58* | *3.29* | *0.96%* | *0.00%* |

### 🔹 หุ้น KBANK (Test Set: 178 วันเทรด หลังตัด Warm-up บริสุทธิ์ 100%)
| โมเดล | Train RMSE | Val RMSE | Test RMSE | Test MAE (บาท) | Error (%) | Dir F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **CatBoost (Huber Loss)** | 1.10 | 1.71 | **2.36** | **1.61** | **0.80%** | **66.27%** |
| RandomForest | 1.01 | 1.72 | 2.41 | 1.64 | 0.82% | 65.03% |
| Ridge | 1.22 | 1.71 | 2.44 | 1.68 | 0.84% | 63.47% |
| XGBoost / HistGB | 0.94 | 1.78 | 2.46 | 1.71 | 0.85% | 60.82% |
| ANN (MLP) | 1.57 | 2.21 | 2.69 | 2.02 | 1.01% | 60.36% |
| SVM | 0.86 | 2.09 | 2.97 | 2.25 | 1.12% | 47.80% |
| *Naive (No-Change Baseline)* | *-* | *-* | *2.63* | *1.84* | *0.92%* | *0.00%* |

---

## 🖼️ 5. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Actual vs Predicted Price Chart:**
  * [ADVANC Actual vs Predicted](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_actual_vs_pred_price.png)
  * [KBANK Actual vs Predicted](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_actual_vs_pred_price.png)
* **All Influential Features Ranked (โชว์ฟีเจอร์ทั้งหมด):**
  * [ADVANC Feature Importance](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_feature_importance_price.png)
  * [KBANK Feature Importance](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_feature_importance_price.png)
* **Model Comparison Benchmark:**
  * [ADVANC Model Comparison](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_model_comparison.png)
  * [KBANK Model Comparison](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_model_comparison.png)

* **Feature Selection Efficiency Curves (SFS vs SBE):**
  * [ADVANC Feature Selection Efficiency](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_feature_selection_efficiency.png)
  * [KBANK Feature Selection Efficiency](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_feature_selection_efficiency.png)
* **Feature Noise & Redundancy Audit (MI + Leave-One-Out Δ RMSE):**
  * [ADVANC Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_feature_noise_audit.png)
  * [KBANK Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_feature_noise_audit.png)

---

## 🚀 6. วิธีรันคำสั่ง
```bash
# รัน Train, Validation, Test และสร้างภาพวิเคราะห์ทั้งหมด
python run.py

# รัน Forward Selection & Backward Elimination วิเคราะห์ Features Efficiency
python run_feature_selection.py

# รัน Feature Noise Diagnostic & สร้างกราฟวินิจฉัย Mutual Information + Leave-One-Out Test
python audit_feature_noise.py

# รัน Diagnostic Error Analysis & Selective Trading (Return Hurdle Filtering & Calendar Effects)
python analyze_backtest_errors.py
```

---

## 🔍 7. Diagnostic Error Analysis & Selective Trading (`analyze_backtest_errors.py`)
1. **Selective Trading (Return Hurdle Filtering):**
   * กรองวันไซด์เวย์ไร้ทิศทาง (Chop Days) โดยเข้าทำเฉพาะวันที่โมเดลคาดว่าราคาจะขยับชัดเจน $|\Delta P\%| \ge \text{Hurdle}$
   * สำหรับ **KBANK:** เมื่อ $|\Delta P\%| \ge 0.6\%$ ความแม่นยำทิศทางราคาพุ่งสูงถึง **80.36%** (จากเดิม 68.48%)
   * สำหรับ **ADVANC:** เมื่อ $|\Delta P\%| \ge 0.4\%$ ความแม่นยำทิศทางราคาพุ่งสูงถึง **73.75%** (จากเดิม 61.96%)
2. **Calendar Anomalies & Dividend Effects:**
   * **Dividend Season (ก.พ.-เม.ย., ส.ค.-ก.ย.):** ทำนายทิศทางราคาได้แม่นยำสูงถึง **74.68%**
   * **Monday Effect (Sentiment Reset):** แม่นยำสูงสุดถึง **75.00% (KBANK)** และ **69.44% (ADVANC)**
   * **Month-End Window Dressing:** ค่า MAE ต่ำลงเหลือเพียง 2.26 บ. (ADVANC) และ 1.56 บ. (KBANK)
3. **Diagnostic Error Classification:**
   * รายงานสาเหตุความผิดพลาดรายวัน: ความผันผวนช่วงประมูลปิด ATC (16:00-16:30 น.), Sideways Noise, และ Reversal Gap พร้อมส่งออกเป็นไฟล์ `backtest/error_analysis_{TICKER}.csv`


