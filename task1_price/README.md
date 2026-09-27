# 📈 Task 1: ทำนายราคาปิดจริงของหุ้น (Exact Price Regression)
> **เป้าหมาย:** ทำนายราคาปิดจริง ($P_{16:30}$) ของหุ้น **ADVANC** และ **KBANK** ณ เวลา 16:00 น. ก่อนตลาดปิด ด้วยสถาปัตยกรรม **3-Fold Rolling Walk-Forward Validation (WFV)**

---

## 🎯 1. รายละเอียดของโจทย์ (Task Formulation)
* **ประเภทโมเดล:** Regression (การวิเคราะห์การถดถอย)
* **กลยุทธ์ทำนาย:** แปลงการทำนายราคาตรง ๆ เป็น **การทำนายเปอร์เซ็นต์ผลตอบแทนประจำวัน ($\Delta P\%$)** เทียบกับราคาปิดเมื่อวาน เพื่อแก้ปัญหา Trend และ Non-stationarity อย่างเด็ดขาด:
$$\hat{P}_{\text{today}} = P_{\text{yesterday}} \times (1 + \hat{\Delta P\%})$$
* **มาตรวัดความแม่นยำ:** 
  * **RMSE** (Root Mean Squared Error เป็นบาท — ตัวชี้วัดหลักตามข้อกำหนดอาจารย์)
  * **MAE** (Mean Absolute Error เป็นบาท)
  * **MAPE / Error %** ($\frac{\text{MAE}}{\bar{P}} \times 100$)
  * **Directional Accuracy / Win Rate (%)** (ความแม่นยำในการทายทิศทางขึ้น/ลงจากการแปลงระดับราคา)

---

## 🛡️ 2. สถาปัตยกรรม 3-Fold Rolling Walk-Forward Validation (Zero Data Leakage 100%)

เพื่อกำจัด **Look-ahead Bias** และ **Peeking Bias** โดยสิ้นเชิง ระบบใช้การจำลองแบบ Rolling Walk-Forward 3 รอบต่อเนื่อง:

```text
Fold 1 (ทดสอบปี 2024): Train [2021–2023] (704 วัน) ────> Blind Test OOS [2024] (243 วัน)
Fold 2 (ทดสอบปี 2025): Train [2022–2024] (727 วัน) ────> Blind Test OOS [2025] (242 วัน)
Fold 3 (ทดสอบปี 2026): Train [2023–2025] (728 วัน) ────> Blind Test OOS [2026] (165 วัน)
```

### การแก้ปัญหา 2 จุดสำคัญตามหลักการ Quantitative Finance:
1. **ป้องกัน Peeking Bias (การเลือกโมเดลด้วย Inner Validation):**
   - ภายใน Train Window ของแต่ละ Fold (~725 วัน) แบ่งข้อมูลออกเป็น **Inner Train (80%)** และ **Inner Val (20% ~145 วันสุดท้าย)**
   - Candidate Models ทุกตัวจะถูกประเมินและคัดเลือกผู้ชนะ (Winner Model) บน Inner Val เท่านั้น
   - **Test Fold ของแต่ละรอบถูกใช้ "ครั้งเดียว (Blind Evaluation)"** สำหรับรายงานผลจริง โดยไม่เคยถูกใช้เลือกโมเดลหรือปรับจูนฟีเจอร์
2. **แก้ปัญหาแถว Test Set หลุดหาย (No Lost Trading Days):**
   - คำนวณ Causal Indicators ครั้งเดียวบนข้อมูลอนุกรมเวลาต่อเนื่อง ทำให้ไม่ต้องทิ้ง 20 วันแรกของ Test Set
   - **ทดสอบครบถ้วนทุกวันทำการรวม 650 วันเต็ม (2024–2026)** ไม่มีแถวตกหล่นแม้แต่วันเดียว

---

## ⚙️ 3. Features เฉพาะที่ใช้ใน Task 1
> **ฟีเจอร์ที่ใช้จริงหลังคัดเลือก** (จาก [`feature_selection/select_features.py`](../feature_selection/select_features.py), รายละเอียดใน [`FEATURE_SELECTION_REPORT.md`](../FEATURE_SELECTION_REPORT.md)):
> * **ADVANC (2 ตัว):** `Volat_20D`, `Overnight_Gap`
> * **KBANK (2 ตัว):** `Volat_20D`, `Overnight_Gap`

**Candidate Features ทั้งหมดก่อนคัดเลือก:**

* **Trend & Moving Averages:** `Dist_EMA5`, `Dist_EMA10`, `Dist_EMA20`, `EMA_Cross_5_20`, `Price_vs_SMA5`, `Price_vs_SMA20`
* **Volatility & Risk:** `BB_PercentB`, `BB_Bandwidth`, `Volat_5D`, `Volat_20D`, `ATR_14`, `Norm_Intraday_Range`
* **Momentum & Lags:** `Lag1_Return`, `Lag2_Return`, `Lag3_Return`, `ROC_1D`, `ROC_3D`, `ROC_5D`, `ROC_10D`
* **Auction Dynamics & Microstructure:** `Overnight_Gap`, `Intraday_Return`, `Price_Velocity`, `Spread_VWAP`, `Vol_Ratio_5D`, `Market_Urgency`, `Vol_Regime_Ratio`, `Price_Acceleration`, `VWAP_Slope`
* **Calendar Seasonality:** `Day_of_Week`, `Is_Monday`, `Is_Friday`, `Month`, `Is_Dividend_Season`, `Is_Month_End`

---

## 📊 4. ผลการทดสอบ 3-Fold Walk-Forward Results (650 วันทำการต่อเนื่อง 2024–2026)

### 🔹 หุ้น ADVANC
| Walk-Forward Fold | สภาวะตลาด (Market Regime) | Winner Model | Test RMSE (บ.) | Test MAE (บ.) | MAPE (%) | Dir Acc (%) | Naive Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | New Bull Cycle Start | 🏆 Ridge | **2.392** | 1.471 | 0.70% | **69.5%** | 2.784 บ. |
| **Fold 2 (2025)** | Steady Expansion | 🏆 CatBoost | **3.263** | 2.539 | 0.98% | **59.1%** | 3.472 บ. |
| **Fold 3 (2026)** | All-Time High Rally (360 บ.) | 🏆 Ridge | **4.270** | 3.156 | 0.91% | **55.8%** | 4.721 บ. |
| **⭐ Overall Mean** | **3 ปีต่อเนื่อง (650 วันเทรด)** | **Dynamic Ensemble** | **3.308 ± 0.94** | **2.389** | **0.86%** | **61.5%** | **3.659 บ.** |

### 🔹 หุ้น KBANK
| Walk-Forward Fold | สภาวะตลาด (Market Regime) | Winner Model | Test RMSE (บ.) | Test MAE (บ.) | MAPE (%) | Dir Acc (%) | Naive Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Rebound & Recovery | 🏆 Ridge | **0.861** | 0.587 | 0.52% | **80.7%** | 1.336 บ. |
| **Fold 2 (2025)** | Strong Bull Rally | 🏆 Ridge | **1.637** | 1.244 | 0.84% | **62.4%** | 1.887 บ. |
| **Fold 3 (2026)** | High Level Volatility | 🏆 XGBoost | **2.448** | 1.684 | 0.83% | **69.1%** | 2.677 บ. |
| **⭐ Overall Mean** | **3 ปีต่อเนื่อง (650 วันเทรด)** | **Dynamic Ensemble** | **1.649 ± 0.79** | **1.172** | **0.73%** | **70.7%** | **1.966 บ.** |

> [!NOTE]
> **Selective Trading Strategy (Expected Return Hurdle):**  
> เมื่อกรองเฉพาะวันที่โมเดลมีสัญญาณชัดเจน ($|\Delta P\%| \ge 0.40\%$) ความแม่นยำ (Directional Win Rate) ของ KBANK พุ่งสูงถึง **77.54%** และที่สัญญาณแรง ($|\Delta P\%| \ge 0.80\%$) ชนะตลาดสูงถึง **83.81%**

---

## 🖼️ 5. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Actual vs Predicted Continuous OOS Chart (พร้อมเส้นแบ่ง 3 Folds):**
  * [ADVANC Actual vs Predicted](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_actual_vs_pred_price.png)
  * [KBANK Actual vs Predicted](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_actual_vs_pred_price.png)
* **Walk-Forward Model Benchmark Comparison (เปรียบเทียบทุกโมเดลข้าม 3 Folds):**
  * [ADVANC Model Comparison](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_model_comparison.png)
  * [KBANK Model Comparison](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_model_comparison.png)
* **Feature Selection & Pruning Trajectory (RFE Importance Efficiency):**
  * [ADVANC RFE Importance Efficiency](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_rfe_importance_efficiency.png)
  * [KBANK RFE Importance Efficiency](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_rfe_importance_efficiency.png)

---

## 🚀 6. คำสั่งในการรัน (Quick Start)
```bash
# รัน Pipeline ทั้งหมดของ Task 1 (Walk-Forward 3 Folds + All Visualizations + Model Artifacts + Error Analysis)
python task1_price/run.py
```
