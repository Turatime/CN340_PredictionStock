# 📈 Task 1 (Next-Day): 1-Day Ahead Closing Price Prediction ($Close_{t+1}$)

> **โมดูลทดลองพิเศษ:** สร้างขึ้นตามข้อเสนอแนะเชิงลึกของอาจารย์ที่ปรึกษา (วิชา CN340) เพื่อทดลองการทำนายราคาปิดล่วงหน้า 1 วันเต็ม (End-of-Day Forecasting: ณ สิ้นวัน $t$ ทำนายราคาปิดวันรุ่งขึ้น $t+1$) ผ่านสถาปัตยกรรม **3-Fold Rolling Walk-Forward Validation (WFV)**

---

## 🎯 1. ที่มาและโจทย์ทางการเงิน (Financial ML Formulation)

ในชีวิตจริงของกองทุนและนักวิเคราะห์เชิงปริมาณ (Quant):
1. **ณ สิ้นวันทำการ $t$ (16:30 น. ตลาดปิด):** ระบบมีข้อมูลราคา Open, High, Low, Close, Volume ของวัน $t$ และอดีตครบถ้วน
2. **โจทย์:** ทายว่าราคาปิดของวันทำการถัดไป ($Close_{t+1}$) จะเป็นกี่บาท
3. **การแปลงตัวแปรเป้าหมาย (Stationary Formulation):**
   $$Y\_Return_{t+1} = \frac{Close_{t+1} - Close_t}{Close_t}$$
   แล้วแปลงกลับเป็นราคาปิดบาทจริง:
   $$\widehat{Close}_{t+1} = Close_t \times (1 + \widehat{Y\_Return}_{t+1})$$
4. **เกณฑ์เปรียบเทียบ (Benchmark):** เปรียบเทียบกับ **Naive Baseline (No-Change Benchmark: $\widehat{Close}_{t+1} = Close_t$)**

---

## 🛡️ 2. สถาปัตยกรรม Walk-Forward Validation & Zero Data Leakage

โมเดลได้รับการปรับปรุงเป็น **3-Fold Rolling Window Walk-Forward Validation (WFV)** ตามมาตรฐาน Time-Series:

```
[ข้อมูลเต็ม 2021-2026: 1,368 วันเทรด]
  │
  ├─ Fold 1: Train 2021-2023 (~700 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery / Inflation Shock]
  ├─ Fold 2: Train 2022-2024 (~722 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (~723 วัน)  ──► Test OOS: 2026 (157 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลาทดสอบ Out-of-Sample ต่อเนื่อง: 642 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
```

### กลไกป้องกัน Data Leakage และ Overfitting:
1. **Inner Validation Model Selection:**
   * ในแต่ละ Fold ช่วง Train Window (~725 วัน) ถูกแบ่งเป็น Inner Train (80%) และ Inner Val (20%)
   * โมเดลผู้ชนะถูกคัดเลือกจากผลลัพธ์บน Inner Val เท่านั้น แล้วจึง Retrain เต็ม Train Window ก่อน Predict บนชุด Test Fold เพียง **ครั้งเดียว**
2. **Causal Pre-computation:**
   * ตัวแปร Features และ Targets คำนวณแบบ Causal บน Full Time Series ก่อนแบ่งตาม Fold Dates ทำให้ไม่มีแถวสูญหายจากการ Warmup ในชุด Test
3. **Squared Error Loss Function:**
   * ทุกโมเดลใช้ Squared Error (MSE / RMSE) เป็นเป้าหมายหลักในการเทรน เพื่อลงโทษ Outlier Error ขนาดใหญ่อย่างเด็ดขาด

---

## ⚙️ ฟีเจอร์ที่ใช้ในโมเดล
> **ฟีเจอร์ที่ใช้จริงหลังคัดเลือก** (จาก [`feature_selection/select_features.py`](../feature_selection/select_features.py), รายละเอียดใน [`FEATURE_SELECTION_REPORT.md`](../FEATURE_SELECTION_REPORT.md)):
> * **ADVANC (7 ตัว):** `Overnight_Gap`, `Lag1_Return`, `Upper_Shadow`, `MACD_Hist`, `Vol_Ratio_5D`, `Is_Dividend_Season`, `Is_Month_End`
> * **KBANK (2 ตัว):** `Overnight_Gap`, `Price_Velocity`

---

## 📊 3. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

> ข้อมูลปี 2024 เดิมมีแท่งค้างจาก Yahoo (Volume = 0, ราคาเท่าวันก่อน) KBANK 75 วัน / ADVANC 54 วัน ซ่อมด้วยราคาจริงจาก TradingView แล้ว (`data/fill_stale_bars.py`) และลบวันหยุด SET 7 วันในปี 2026 ตัวเลขด้านล่างเทรนใหม่บนข้อมูลที่ซ่อมแล้ว

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 642 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test RMSE (฿) | Test MAE (฿) | Dir Acc (%) | Naive RMSE (฿) | ชนะ Naive |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 RandomForest | **2.951** | **2.024** | 53.09% | 2.963 | **+0.012 ฿** |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 Ridge | **3.463** | **2.611** | 53.72% | 3.502 | **+0.038 ฿** |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 RandomForest | **4.937** | **3.753** | 38.22% | 4.805 | -0.132 ฿ |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **3.784 ± 1.031** | **2.796** | **48.34%** | **3.756** | -0.027 ฿ |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 642 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test RMSE (฿) | Test MAE (฿) | Dir Acc (%) | Naive RMSE (฿) | ชนะ Naive |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 CatBoost | **1.364** | **0.998** | 53.09% | 1.351 | -0.013 ฿ |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 Ridge | **1.878** | **1.326** | 47.93% | 1.884 | **+0.006 ฿** |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 Ridge | **2.737** | **2.005** | 47.77% | 2.744 | **+0.007 ฿** |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **1.993 ± 0.694** | **1.443** | **49.60%** | **1.993** | -0.000 ฿ |

---

## 💰 4. การวิเคราะห์จุดคุ้มทุน (Break-Even Point & Commission Simulation)

จำลองเงินทุน **100,000 บาท** แบบ Long-only ถือข้ามคืน ($Close_t \to Close_{t+1}$) ซื้อเฉพาะวันที่ทายขึ้นเกิน Hurdle คิดค่าคอม 0.168% ต่อขา (ไป-กลับ 0.336%) + Slippage 1 Tick ตามตาราง SET ทุกเทรด

**ADVANC** (642 วัน)

| Hurdle | เทรด | ข้าม | Win Rate | Net Return | Max DD | ค่าคอม+Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All Up (0.0%) | 391 | 251 | 46.29% | -88.57% | -88.50% | 266,231 ฿ |
| ΔP% | >= 0.3% | 72 | 570 | 45.83% | -36,125 ฿ | -35.49% |
| ΔP% | >= 0.5% | 15 | 627 | 60.00% | -1,036 ฿ | -4.08% |
| ΔP% | >= 0.7% | 5 | 637 | 80.00% | +2,793 ฿ | -0.68% |
| ΔP% | >= 1.0% | 1 | 641 | 100.00% | +1,765 ฿ | 0.00% |

**KBANK** (642 วัน)

| Hurdle | เทรด | ข้าม | Win Rate | Net Return | Max DD | ค่าคอม+Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All Up (0.0%) | 445 | 197 | 47.87% | -91.86% | -91.56% | 311,044 ฿ |
| ΔP% | >= 0.3% | 5 | 637 | 60.00% | +436 ฿ | -1.39% |
| ΔP% | >= 0.5% | 1 | 641 | 0.00% | -699 ฿ | 0.00% |
> **💡 ข้อสรุป:** เทรดทุกวันที่ทายขึ้นโดนต้นทุนกินจนขาดทุนหนัก ส่วนเกณฑ์สูงเทรดน้อยมาก (หลักสิบครั้ง) ผลบวก/ลบที่เห็นจึงยังไม่พอจะสรุปว่ามี edge

---

## 🖼️ 5. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Actual vs Predicted Next-Day Price (WFV 642 Days with Fold Markers):**
  * [ADVANC Actual vs Predicted](plots/ADVANC_actual_vs_pred_price_next_day.png)
  * [KBANK Actual vs Predicted](plots/KBANK_actual_vs_pred_price_next_day.png)
* **Model Benchmark Comparison Across Folds:**
  * [ADVANC Model Comparison](plots/ADVANC_model_comparison.png)
  * [KBANK Model Comparison](plots/KBANK_model_comparison.png)
* **Cumulative PnL Break-Even Trajectory:**
  * [ADVANC Cumulative PnL](plots/ADVANC_cumulative_pnl_break_even.png)
  * [KBANK Cumulative PnL](plots/KBANK_cumulative_pnl_break_even.png)
* **RFE Feature Importance & Pruning Trajectory:**
  * [ADVANC RFE Efficiency](plots/ADVANC_rfe_importance_efficiency.png)
  * [KBANK RFE Efficiency](plots/KBANK_rfe_importance_efficiency.png)

---

## 🚀 6. วิธีรันคำสั่ง
```bash
# รัน 3-Fold Rolling Walk-Forward Pipeline ครบทั้ง 2 หุ้น
python run.py
```
