# 📊 Task 2: ทำนายทิศทางราคาปิด (Direction Classification Up/Down)
> **เป้าหมาย:** ทำนายทิศทางการเคลื่อนไหวของราคาปิด ($P_{16:30}$) ของหุ้น **ADVANC** และ **KBANK** เทียบกับราคาปิดเมื่อวาน ว่าจะ **ขึ้น (1 - Up)** หรือ **ลง/เสมอ (0 - Down)**

---

## 🎯 1. รายละเอียดของโจทย์ (Task Formulation)
* **ประเภทโมเดล:** Binary Classification (การจำแนกประเภท 2 กลุ่ม)
* **ตัวแปรเป้าหมาย ($Y$):**
  $$Y_{\text{Direction}} = \begin{cases} 1 & \text{ถ้า } P_{t} > P_{t-1} \text{ (ราคาปิดขึ้น)} \\ 0 & \text{ถ้า } P_{t} \le P_{t-1} \text{ (ราคาปิดลงหรือเท่าเดิม)} \end{cases}$$
* **มาตรวัดความแม่นยำ:**
  * **Accuracy (%)**, **Precision (%)**, **Recall (%)**, **F1-Score (%)**
  * เปรียบเทียบกับ Naive Baseline (Majority Class จากช่วง Train)

---

## 🛡️ 2. สถาปัตยกรรม Walk-Forward Validation & การป้องกัน Data Leakage
โมเดลได้รับการปรับปรุงเป็น **3-Fold Rolling Window Walk-Forward Validation (WFV)** ตามมาตรฐาน Quantitative Finance ระดับสากล:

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
1. **Model Selection via Inner Validation (ไม่เห็นข้อมูล Test เด็ดขาด):**
   * ในแต่ละ Fold ข้อมูลช่วง Train (~725 วัน) จะถูกแบ่งแบบ Time-Series เป็น **Inner Train (80%)** และ **Inner Val (20%)**
   * โมเดลผู้ชนะ (Winner Model) จะถูกคัดเลือกจากผลลัพธ์บน Inner Val เท่านั้น
   * เมื่อได้โมเดลผู้ชนะแล้ว จึง Retrain ด้วยข้อมูล Train เต็มก้อน (~725 วัน) แล้วนำไป Predict บนชุด Test Fold นั้นๆ เพียง **ครั้งเดียว (Strictly Blind Test)**
2. **Causal Indicator Pre-computation (Zero Warmup Drop):**
   * Technical Indicators ทั้งหมดคำนวณแบบ Causal Backward-looking บน Full History จากนั้นแบ่งชิ้นข้อมูลตามขอบเขตของ Fold ทำให้ช่วงต้นปีของ Test Set ไม่เสียข้อมูล Warmup ไปเลยแม้แต่วันเดียว
3. **Scaling Boundary:**
   * `StandardScaler` ฟิตเฉพาะบนชุด Train ของแต่ละ Fold เท่านั้น

---

## ⚙️ 3. Features เฉพาะที่ใช้ใน Task 2
* **Momentum Oscillators:** `Stoch_K`, `Stoch_D`, `CCI_20`, `RSI_14`, `MACD_Hist`
* **Price Velocity & Trend:** `Price_Velocity`, `ROC_1D`, `ROC_3D`, `ROC_5D`, `Dist_EMA5`, `Dist_EMA10`
* **Candlestick Price Action:** `Upper_Shadow`, `Lower_Shadow`, `Shadow_Ratio`
* **Intraday & Microstructure:** `Overnight_Gap`, `Intraday_Return`, `Spread_VWAP`, `Vol_Ratio_5D`

---

## 📊 4. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 650 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 StackingEnsemble | **76.13%** | **57.97%** | 68.97% | 50.00% | 67.08% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 CatBoost | **59.92%** | **47.57%** | 55.70% | 41.51% | 56.20% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 XGBoost | **66.06%** | **57.58%** | 67.86% | 50.00% | 53.94% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **67.37 ± 8.19%** | **54.37%** | **64.18%** | **47.17%** | **59.07%** |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 650 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 LogisticRegression | **70.78%** | **63.21%** | 56.48% | 71.76% | 65.02% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 RandomForest | **63.64%** | **54.64%** | 62.35% | 48.62% | 54.96% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 ANN | **59.39%** | **51.80%** | 57.14% | 47.37% | 53.94% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **64.60 ± 5.76%** | **56.55%** | **58.66%** | **55.92%** | **57.97%** |

---

## 💎 5. Selective Trading & Diagnostic Error Analysis
จากการวิเคราะห์ความผิดพลาดระดับ Microstructure ใน 650 วันเทรดจริง:

### กลยุทธ์ Selective Confidence Threshold:
* **ADVANC:**
  * All Days: Win Rate = 65.85%
  * Confidence $\ge$ 55%: Win Rate = **67.65%** (577 วัน)
  * Confidence $\ge$ 60%: Win Rate = **69.86%** (438 วัน)
  * Confidence $\ge$ 65%: Win Rate = **72.10%** (276 วัน)
* **KBANK:**
  * All Days: Win Rate = 64.77%
  * Confidence $\ge$ 55%: Win Rate = **66.96%** (578 วัน)
  * Confidence $\ge$ 60%: Win Rate = **67.72%** (474 วัน)
  * Confidence $\ge$ 65%: Win Rate = **70.62%** (371 วัน)

### พฤติกรรมตามฤดูกาล (Seasonality & Calendar Effects):
* **Monday Effect:** วันจันทร์ให้อัตราความแม่นยำสูงที่สุดสำหรับทั้งสองหุ้น (ADVANC: 68.91%, KBANK: 67.23%) เนื่องจากโมเดลจับ Sentiment Reset ข้ามสัปดาห์ได้ชัดเจน
* **Dividend Season (XD):** อัตราความแม่นยำช่วงฤดูกาลปันผล (ก.พ.-เม.ย. และ ส.ค.-ก.ย.) สูงถึง 66-67%

---

## 🖼️ 6. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Confusion Matrix & Win Rate Report (WFV 650 Days):**
  * [ADVANC Confusion Matrix](plots/ADVANC_cm_direction.png)
  * [KBANK Confusion Matrix](plots/KBANK_cm_direction.png)
* **Walk-Forward Model Comparison Across Folds:**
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
