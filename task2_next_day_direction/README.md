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
[ข้อมูลเต็ม 2021-2026: 1,368 วันเทรด]
  │
  ├─ Fold 1: Train 2021-2023 (~700 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery / Inflation Shock]
  ├─ Fold 2: Train 2022-2024 (~722 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (~723 วัน)  ──► Test OOS: 2026 (157 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลาทดสอบ Out-of-Sample ต่อเนื่อง: 642 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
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

> ข้อมูลปี 2024 เดิมมีแท่งค้างจาก Yahoo (Volume = 0, ราคาเท่าวันก่อน) KBANK 75 วัน / ADVANC 54 วัน ซ่อมด้วยราคาจริงจาก TradingView แล้ว (`data/fill_stale_bars.py`) และลบวันหยุด SET 7 วันในปี 2026 ตัวเลขด้านล่างเทรนใหม่บนข้อมูลที่ซ่อมแล้ว

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 642 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 LogisticRegression | **57.61%** | **38.32%** | 57.14% | 28.83% | 54.32% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 SVM | **52.89%** | **18.57%** | 40.62% | 12.04% | 55.37% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 CatBoost | **45.86%** | **20.56%** | 34.38% | 14.67% | 52.23% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **52.12 ± 5.91%** | **25.82%** | **44.05%** | **18.51%** | **53.97%** |

### 🔹 หุ้น KBANK (Out-of-Sample รวม 642 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 CatBoost | **53.09%** | **18.57%** | 59.09% | 11.02% | 51.44% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 SVM | **53.31%** | **38.92%** | 48.00% | 32.73% | 54.55% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 SVM | **48.41%** | **16.49%** | 38.10% | 10.53% | 51.59% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **51.60 ± 2.77%** | **24.66%** | **48.40%** | **18.09%** | **52.53%** |

> **💡 ข้อสังเกตเชิงปริมาณ:** Recall ต่ำ (โมเดลทาย Up น้อย) และ Accuracy ใกล้ Naive Majority ในทุก fold จึง **ยังไม่มี Statistical Edge ที่เชื่อถือได้** · หลังซ่อมแท่งค้าง Naive Majority ของ KBANK ปี 2024 ลดจาก 65.02% เหลือ 51.44%

---

## 💰 4. การวิเคราะห์จุดคุ้มทุน (Break-Even Point & Confidence Filtering)

Long-only ซื้อเมื่อ P(Up) ผ่านเกณฑ์ ถือข้ามคืน คิดค่าคอม 0.336% ไป-กลับ + Slippage 1 Tick ทุกเทรด (เงินทุน 100,000 บาท)

**ADVANC** (642 วัน)

| เกณฑ์ | เทรด | ข้าม | Win Rate | Net Return | Max DD | ค่าคอม+Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All Up Signals (P >= 0.50) | 88 | 554 | 48.86% | -33.51% | -33.99% | 59,919 ฿ |
| P(Up) >= 0.53 | 64 | 578 | 46.88% | -27.38% | -29.33% | 43,577 ฿ |
| P(Up) >= 0.55 | 44 | 598 | 47.73% | -18.40% | -20.60% | 29,959 ฿ |
| P(Up) >= 0.58 | 30 | 612 | 46.67% | -14.07% | -15.75% | 20,427 ฿ |
| P(Up) >= 0.60 | 24 | 618 | 50.00% | -8.40% | -9.71% | 16,342 ฿ |

**KBANK** (642 วัน)

| เกณฑ์ | เทรด | ข้าม | Win Rate | Net Return | Max DD | ค่าคอม+Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All Up Signals (P >= 0.50) | 83 | 559 | 49.40% | -23.76% | -25.59% | 58,015 ฿ |
| P(Up) >= 0.53 | 35 | 607 | 48.57% | -12.52% | -14.66% | 24,464 ฿ |
| P(Up) >= 0.55 | 19 | 623 | 57.89% | **+2.52%** | -5.72% | 13,281 ฿ |
| P(Up) >= 0.58 | 5 | 637 | 80.00% | **+4.10%** | -1.96% | 3,495 ฿ |
| P(Up) >= 0.60 | 1 | 641 | 0.00% | -1.51% | -1.51% | 699 ฿ |

---

## 🖼️ 5. ภาพผลลัพธ์การวิเคราะห์ (Visualizations in `plots/`)
* **Next-Day Direction Confusion Matrix (WFV 642 Days):**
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
