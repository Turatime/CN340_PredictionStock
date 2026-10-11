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
[ข้อมูลเต็ม 2021-2026: 1,368 วันเทรด]
  │
  ├─ Fold 1: Train 2021-2023 (~700 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery / Inflation Shock]
  ├─ Fold 2: Train 2022-2024 (~722 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (~723 วัน)  ──► Test OOS: 2026 (158 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลาทดสอบ Out-of-Sample ต่อเนื่อง: 643 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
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
> **ฟีเจอร์ที่ใช้จริงหลังคัดเลือก** (จาก [`feature_selection/select_features.py`](../feature_selection/select_features.py), รายละเอียดใน [`FEATURE_SELECTION_REPORT.md`](../FEATURE_SELECTION_REPORT.md)):
> * **ADVANC (7 ตัว):** `RSI_14`, `MACD_Hist`, `Price_Velocity`, `Upper_Shadow`, `Overnight_Gap`, `ROC_1D`, `Lag1_Return`
> * **KBANK (5 ตัว):** `RSI_14`, `MACD_Hist`, `Overnight_Gap`, `Norm_Intraday_Range`, `Garman_Klass_Vol`

**Candidate Features ทั้งหมดก่อนคัดเลือก:**

* **Momentum Oscillators:** `Stoch_K`, `Stoch_D`, `CCI_20`, `RSI_14`, `MACD_Hist`
* **Price Velocity & Trend:** `Price_Velocity`, `ROC_1D`, `ROC_3D`, `ROC_5D`, `Dist_EMA5`, `Dist_EMA10`
* **Candlestick Price Action:** `Upper_Shadow`, `Lower_Shadow`, `Shadow_Ratio`
* **Intraday & Microstructure:** `Overnight_Gap`, `Intraday_Return`, `Spread_VWAP`, `Vol_Ratio_5D`

---

## 📊 4. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

> ข้อมูลปี 2024 เดิมมีแท่งค้างจาก Yahoo (Volume = 0, ราคาเท่าวันก่อน) KBANK 75 วัน / ADVANC 54 วัน ซ่อมด้วยราคาจริงจาก TradingView แล้ว (`data/fill_stale_bars.py`) และลบวันหยุด SET 7 วันในปี 2026 ตัวเลขด้านล่างเทรนใหม่บนข้อมูลที่ซ่อมแล้ว

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 643 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 XGBoost | **62.96%** | **52.13%** | 64.47% | 43.75% | 53.91% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 CatBoost | **61.57%** | **53.73%** | 57.45% | 50.47% | 55.79% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 RandomForest | **67.09%** | **62.86%** | 68.75% | 57.89% | 51.90% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **63.87 ± 2.87%** | **56.24%** | **63.56%** | **50.70%** | **53.86%** |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 643 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 StackingEnsemble | **67.90%** | **61.39%** | 73.81% | 52.54% | 51.44% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 LogisticRegression | **63.22%** | **53.89%** | 62.65% | 47.27% | 54.55% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 RandomForest | **65.19%** | **58.65%** | 68.42% | 51.32% | 51.90% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **65.44 ± 2.35%** | **57.97%** | **68.29%** | **50.38%** | **52.63%** |

---

## 💎 5. Selective Trading & Diagnostic Error Analysis
จากการวิเคราะห์ความผิดพลาดระดับ Microstructure ใน 643 วันเทรดจริง:

### กลยุทธ์ Selective Confidence Threshold:

Long-only ซื้อเมื่อทายขึ้นและความมั่นใจผ่านเกณฑ์ คิดค่าคอม + Slippage ทุกเทรด (เงินทุน 100,000 บาท)

**ADVANC** (643 วัน)

| เกณฑ์ | เทรด | ข้าม | Win Rate | Net Return | Max DD | ค่าคอม+Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All Up (>= 50%) | 234 | 409 | 62.82% | -9.34% | -18.92% | 159,308 ฿ |
| Up & Conf >= 55% | 180 | 463 | 65.00% | **+9.15%** | -10.28% | 122,544 ฿ |
| Up & Conf >= 60% | 135 | 508 | 68.15% | **+15.01%** | -10.07% | 91,908 ฿ |
| Up & Conf >= 65% | 84 | 559 | 66.67% | **+14.26%** | -4.35% | 57,187 ฿ |

**KBANK** (643 วัน)

| เกณฑ์ | เทรด | ข้าม | Win Rate | Net Return | Max DD | ค่าคอม+Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All Up (>= 50%) | 224 | 419 | 68.30% | **+11.49%** | -13.08% | 156,585 ฿ |
| Up & Conf >= 55% | 162 | 481 | 73.46% | **+34.90%** | -7.56% | 113,245 ฿ |
| Up & Conf >= 60% | 134 | 509 | 75.37% | **+39.60%** | -7.56% | 93,672 ฿ |
| Up & Conf >= 65% | 103 | 540 | 80.58% | **+46.32%** | -6.91% | 72,001 ฿ |

### พฤติกรรมตามฤดูกาล (Seasonality & Calendar Effects):
* **Day of Week:** ความแม่นยำต่างกันไม่มาก ADVANC จันทร์ 62.39% / ศุกร์ 63.70% / กลางสัปดาห์ 63.68% · KBANK จันทร์ 64.10% / ศุกร์ 62.22% / กลางสัปดาห์ 67.01%
* **Dividend Season (XD):** ช่วงฤดูกาลปันผล (ก.พ.-เม.ย. และ ส.ค.-ก.ย.) แม่นกว่าวันปกติเล็กน้อย ADVANC 66.31% vs 61.26% · KBANK 68.10% vs 63.46%
* **Month End (วันที่ ≥ 25):** แม่นน้อยกว่าวันปกติ ADVANC 60.43% vs 64.29% · KBANK 61.15% vs 66.67%

---

## 🖼️ 6. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Confusion Matrix & Win Rate Report (WFV 643 Days):**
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
