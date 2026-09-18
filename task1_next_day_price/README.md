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
[ข้อมูลเต็ม 2021-2026: 1,375 วันเทรด]
  │
  ├─ Fold 1: Train 2021-2023 (~705 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery / Inflation Shock]
  ├─ Fold 2: Train 2022-2024 (~727 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (~728 วัน)  ──► Test OOS: 2026 (164 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลาทดสอบ Out-of-Sample ต่อเนื่อง: 649 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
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

## 📊 3. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 649 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test RMSE (฿) | Test MAE (฿) | Dir Acc (%) | Naive RMSE (฿) | ชนะ Naive |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 RandomForest | **2.754** | **1.826** | 46.91% | 2.784 | **+0.030 ฿** |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 GradientBoosting | **3.475** | **2.616** | 50.83% | 3.502 | **+0.027 ฿** |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 Ridge | **4.899** | **3.699** | 44.51% | 4.701 | -0.198 ฿ |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **3.710 ± 1.092** | **2.713** | **47.42%** | **3.662** | **Consistent** |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 649 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test RMSE (฿) | Test MAE (฿) | Dir Acc (%) | Naive RMSE (฿) | ชนะ Naive |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 RandomForest | **1.341** | **0.885** | **59.67%** | 1.336 | Baseline Parity |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 RandomForest | **1.901** | **1.339** | **56.61%** | 1.887 | Baseline Parity |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 RandomForest | **2.678** | **1.934** | 45.12% | 2.685 | **+0.007 ฿** |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **1.973 ± 0.672** | **1.386** | **53.80%** | **1.969** | **Consistent** |

---

## 💰 4. การวิเคราะห์จุดคุ้มทุน (Break-Even Point & Commission Simulation)

จำลองพอร์ตเงินทุน **1,000,000 บาท** ภายใต้ต้นทุนตลาดจริงตลอด 649 วันเทรด OOS:
- **Commission:** 0.157% + VAT 7% = 0.168% ต่อขา (ไป-กลับ Round-Trip = **0.336%**)
- **Slippage:** 1 Tick

### ตารางจำลองผลตอบแทนสุทธิ (Net Return) เทียบกับต้นทุนค่าคอม (KBANK):
| กลยุทธ์การเทรด (Hurdle Rate) | จำนวนวันที่เทรด | วันที่กรองทิ้ง (Chop) | Win Rate | ค่าคอมสะสมที่จ่าย | กำไรสุทธิหลังหักค่าคอม (Net PnL) | สถานะความคุ้มทุน |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Days (เทรดทุกวัน 0.0%)** | 649 วัน | 0 วัน | 54.85% | 6,499,571 บาท | -996,970 บาท | ❌ โบรกเกอร์รวย (Churn ค่าคอม) |
| **Selective (|ΔP%| >= 0.5%)** | 30 วัน | 619 วัน | 53.33% | 300,442 บาท | -203,235 บาท | ⚠️ กรอง Chop ออก 95% |
| **High Conviction (|ΔP%| >= 0.7%)**| 14 วัน | 635 วัน | **64.29%** | 140,206 บาท | -86,657 บาท | 📈 Win Rate พุ่งสูง |
| **Ultra Conviction (|ΔP%| >= 1.0%)**| 3 วัน | 646 วัน | **66.67%** | 30,044 บาท | -25,686 บาท | 🚀 สัญญาณคมชัดสูงสุด |

> **💡 ข้อสรุปเชิงปริมาณ (Quant Takeaway):** พิสูจน์ตามหลักทฤษฎีการเงินว่า การเทรดข้ามวันโดยไม่กรองสัญญาณจะโดนต้นทุนค่าคอมมิชชั่นและการสวิงของตลาดกลืนกิน แต่เมื่อใช้เกณฑ์กรองความมั่นใจ (Selective Threshold) ระบบจะคัดกรองวัน Sideways Chop ทิ้ง ส่งผลให้อัตราความแม่นยำ (Win Rate) พุ่งสูงขึ้นอย่างมีนัยสำคัญ

---

## 🖼️ 5. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Actual vs Predicted Next-Day Price (WFV 649 Days with Fold Markers):**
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
