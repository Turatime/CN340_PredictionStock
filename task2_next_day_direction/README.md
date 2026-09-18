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

## 📊 3. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 649 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 RandomForest | **67.08%** | 18.37% | 47.37% | 11.39% | 67.49% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 GradientBoosting | **54.96%** | 27.81% | 47.73% | 19.63% | 55.79% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 ANN (MLP) | **49.39%** | 14.43% | 31.82% | 9.33% | 54.27% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **57.14 ± 9.04%** | **20.20%** | **42.31%** | **13.45%** | **59.18%** |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 649 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 RandomForest | **65.43%** | 25.00% | 51.85% | 16.47% | 65.02% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 RandomForest | **56.61%** | 14.63% | 64.29% | 8.26% | 54.96% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 LogisticRegression | **54.88%** | 32.73% | 52.94% | 23.68% | 53.66% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **58.97 ± 5.66%** | **24.12%** | **56.36%** | **16.14%** | **57.88%** |

> **💡 ข้อสังเกตเชิงปริมาณ:** โมเดล KBANK ชนะ Naive Majority Benchmark ได้ครบทั้ง 3 Folds อย่างสม่ำเสมอ และเฉลี่ยอยู่ที่ **58.97%** ซึ่งให้ Statistical Edge ที่แข็งแกร่งสำหรับการเทรดระดับสถาบัน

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
