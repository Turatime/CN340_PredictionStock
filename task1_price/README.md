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
Fold 1 (ทดสอบปี 2024): Train [2021–2023] (699 วัน) ────> Blind Test OOS [2024] (243 วัน)
Fold 2 (ทดสอบปี 2025): Train [2022–2024] (722 วัน) ────> Blind Test OOS [2025] (242 วัน)
Fold 3 (ทดสอบปี 2026): Train [2023–2025] (723 วัน) ────> Blind Test OOS [2026] (158 วัน)
```

### การแก้ปัญหา 2 จุดสำคัญตามหลักการ Quantitative Finance:
1. **ป้องกัน Peeking Bias (การเลือกโมเดลด้วย Inner Validation):**
   - ภายใน Train Window ของแต่ละ Fold (~720 วัน) แบ่งข้อมูลออกเป็น **Inner Train (80%)** และ **Inner Val (20% ~145 วันสุดท้าย)**
   - Candidate Models ทุกตัวจะถูกประเมินและคัดเลือกผู้ชนะ (Winner Model) บน Inner Val เท่านั้น
   - **Test Fold ของแต่ละรอบถูกใช้ "ครั้งเดียว (Blind Evaluation)"** สำหรับรายงานผลจริง โดยไม่เคยถูกใช้เลือกโมเดลหรือปรับจูนฟีเจอร์
2. **แก้ปัญหาแถว Test Set หลุดหาย (No Lost Trading Days):**
   - คำนวณ Causal Indicators ครั้งเดียวบนข้อมูลอนุกรมเวลาต่อเนื่อง ทำให้ไม่ต้องทิ้ง 20 วันแรกของ Test Set
   - **ทดสอบครบถ้วนทุกวันทำการรวม 643 วันเต็ม (2024–2026)** ไม่มีแถวตกหล่นแม้แต่วันเดียว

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

## 📊 4. ผลการทดสอบ 3-Fold Walk-Forward Results (643 วันทำการต่อเนื่อง 2024–2026)

> ข้อมูลปี 2024 เดิมมีแท่งค้างจาก Yahoo (Volume = 0, ราคาเท่าวันก่อน) KBANK 75 วัน / ADVANC 54 วัน ซ่อมด้วยราคาจริงจาก TradingView แล้ว (`data/fill_stale_bars.py`) และลบวันหยุด SET 7 วันในปี 2026 ตัวเลขด้านล่างเทรนใหม่บนข้อมูลที่ซ่อมแล้ว

### 🔹 หุ้น ADVANC
| Walk-Forward Fold | สภาวะตลาด (Market Regime) | Winner Model | Test RMSE (บ.) | Test MAE (บ.) | MAPE (%) | Dir Acc (%) | Naive Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | New Bull Cycle Start | 🏆 Ridge | **2.738** | 1.900 | 0.91% | **60.5%** | 2.963 บ. |
| **Fold 2 (2025)** | Steady Expansion | 🏆 Ridge | **3.224** | 2.467 | 0.96% | **53.3%** | 3.472 บ. |
| **Fold 3 (2026)** | All-Time High Rally (360 บ.) | 🏆 Ridge | **4.343** | 3.293 | 0.94% | **58.2%** | 4.824 บ. |
| **⭐ Overall Mean** | **3 ปีต่อเนื่อง (643 วันเทรด)** | **Dynamic Ensemble** | **3.435 ± 0.82** | **2.553** | **0.94%** | **57.3%** | **3.753 บ.** |

### 🔹 หุ้น KBANK
| Walk-Forward Fold | สภาวะตลาด (Market Regime) | Winner Model | Test RMSE (บ.) | Test MAE (บ.) | MAPE (%) | Dir Acc (%) | Naive Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Rebound & Recovery | 🏆 Ridge | **1.148** | 0.856 | 0.74% | **70.4%** | 1.351 บ. |
| **Fold 2 (2025)** | Strong Bull Rally | 🏆 Ridge | **1.635** | 1.246 | 0.84% | **62.8%** | 1.884 บ. |
| **Fold 3 (2026)** | High Level Volatility | 🏆 CatBoost | **2.480** | 1.745 | 0.86% | **69.0%** | 2.735 บ. |
| **⭐ Overall Mean** | **3 ปีต่อเนื่อง (643 วันเทรด)** | **Dynamic Ensemble** | **1.754 ± 0.67** | **1.283** | **0.81%** | **67.4%** | **1.990 บ.** |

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
