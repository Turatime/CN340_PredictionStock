# 🧭 Task 2 (Next-Day): 1-Day Ahead Direction Classification (T+1 Up/Down)

> **โมดูลทดลองพิเศษ:** สร้างขึ้นตามข้อเสนอแนะเชิงลึกของอาจารย์ที่ปรึกษา (วิชา CN340) เพื่อทำนายทิศทางราคาล่วงหน้า 1 วันเต็ม (ณ สิ้นวัน $t$ ทำนายว่าราคาปิดของวันพรุ่งนี้ $Close_{t+1}$ จะขึ้นหรือลง) ผ่านสถาปัตยกรรม **3-Fold Rolling Window Walk-Forward Validation (WFV)**

---

## 🎯 1. ที่มาและโจทย์ทางการเงิน (Financial Formulation)

- **จุดเวลา:** ณ สิ้นวันทำการ $t$ (16:30 น. ตลาดปิดสมบูรณ์) ทราบราคา OHLCV ครบถ้วน
- **เป้าหมาย:** ทำนายทิศทางราคาปิดของวันทำการถัดไป ($Close_{t+1}$):
  $$Y\_Direction_{t+1} = \begin{cases} 1 & \text{ถ้า } Close_{t+1} > Close_t \text{ (ขึ้น / UP)} \\ 0 & \text{ถ้า } Close_{t+1} \le Close_t \text{ (ลงหรือเท่าเดิม / DOWN)} \end{cases}$$
- **Baseline:** 50.00% (Random Walk Benchmark) และ Naive Majority จากช่วง Train

---

## 🛡️ 2. สถาปัตยกรรม Walk-Forward Validation & Zero Data Leakage

```
[ข้อมูลเต็ม 2021-2026: 1,375 วันเทรด]
  │
  ├─ Fold 1: Train 2021-2023 (~705 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery / Inflation Shock]
  ├─ Fold 2: Train 2022-2024 (~727 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (~728 วัน)  ──► Test OOS: 2026 (164 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลาทดสอบ Out-of-Sample ต่อเนื่อง: 649 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
```

### กลไกป้องกัน Data Leakage และ Look-ahead Bias:
1. **Inner Validation Selection:** ในแต่ละ Fold แบ่งช่วง Train เป็น Inner Train (80%) และ Inner Val (20%) คัดเลือกโมเดลที่ดีที่สุดแล้วจึง Retrain ก่อนทดสอบ OOS ครั้งเดียว
2. **Causal Pre-computation:** คำนวณ Features ล่วงหน้าบนข้อมูลเต็ม ไร้ปัญหา Warmup Data Loss ในชุดทดสอบ

---

## ⚙️ ฟีเจอร์ที่ใช้ในโมเดล
> **ฟีเจอร์ที่ใช้จริงหลังคัดเลือก** (จาก [`feature_selection/select_features.py`](../feature_selection/select_features.py), รายละเอียดใน [`FEATURE_SELECTION_REPORT.md`](../FEATURE_SELECTION_REPORT.md)):
> * **ADVANC (12 ตัว):** `Overnight_Gap`, `Lag1_Return`, `Lag3_Return`, `Price_Velocity`, `BB_Bandwidth`, `Volat_5D`, `Volat_20D`, `RSI_14`, `MACD_Hist`, `Vol_Ratio_5D`, `Is_Friday`, `Is_Month_End`
> * **KBANK (7 ตัว):** `ROC_5D`, `Overnight_Gap`, `Lag2_Return`, `BB_PercentB`, `Upper_Shadow`, `RSI_14`, `MACD_Hist`

---

## 📊 3. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 649 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 LogisticRegression | **62.55%** | **33.58%** | 39.66% | 29.11% | 67.49% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 LogisticRegression | **56.20%** | **8.62%** | 55.56% | 4.67% | 55.79% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 CatBoost | **54.27%** | **11.76%** | 50.00% | 6.67% | 54.27% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **57.67 ± 4.33%** | **17.99%** | **48.40%** | **13.48%** | **59.18%** |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 649 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 CatBoost | **65.02%** | **23.42%** | 50.00% | 15.29% | 65.02% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 RandomForest | **54.96%** | **6.84%** | 50.00% | 3.67% | 54.96% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 LogisticRegression | **52.44%** | **32.76%** | 47.50% | 25.00% | 53.66% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **57.47 ± 6.66%** | **21.01%** | **49.17%** | **14.65%** | **57.88%** |

> **💡 ข้อสังเกตเชิงปริมาณ:** ทั้งสองหุ้นทาย Up เพียง 11–12% ของวัน ผลจึงเกือบเท่าการทายเสียงข้างมาก (ADVANC ชนะ Majority เล็กน้อยเฉพาะ Fold 2: 56.20% vs 55.79%; KBANK เท่ากับ Majority ใน Fold 1–2 และแพ้ใน Fold 3) Balanced Accuracy รวม 50.7% / 51.7% จึง **ไม่มี Statistical Edge ที่เชื่อถือได้**

---

## 💰 4. การวิเคราะห์จุดคุ้มทุน (Break-Even Point & Confidence Filtering)
* เมื่อใช้เกณฑ์กรองความมั่นใจ Confidence $P(\text{Up}) \ge 0.60$ หรือ $\le 0.40$:
  * **ADVANC:** Win Rate ปรับตัวขึ้นเป็น **61.31%** (คัดกรองวันไซด์เวย์ออก 313 วัน)
  * ลดค่าคอมมิชชั่นสะสมที่ต้องจ่ายให้โบรกเกอร์ลงเกือบ 50%

---

## 🖼️ 5. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Next-Day Direction Confusion Matrix (WFV 649 Days):**
  * [ADVANC Confusion Matrix](plots/ADVANC_cm_direction_next_day.png)
  * [KBANK Confusion Matrix](plots/KBANK_cm_direction_next_day.png)
* **Model Benchmark Comparison Across Folds:**
  * [ADVANC Model Comparison](plots/ADVANC_model_comparison.png)
  * [KBANK Model Comparison](plots/KBANK_model_comparison.png)
* **Cumulative PnL Break-Even Trajectory:**
  * [ADVANC Cumulative PnL](plots/ADVANC_cumulative_pnl_break_even.png)
  * [KBANK Cumulative PnL](plots/KBANK_cumulative_pnl_break_even.png)
* **RFE Feature Importance Trajectory:**
  * [ADVANC RFE Efficiency](plots/ADVANC_rfe_importance_efficiency.png)
  * [KBANK RFE Efficiency](plots/KBANK_rfe_importance_efficiency.png)

---

## 🚀 6. วิธีรันคำสั่ง
```bash
# รัน 3-Fold Rolling Walk-Forward Pipeline ครบทั้ง 2 หุ้น
python run.py
```
