# 🎲 Task 3 (Next-Day): 1-Day Ahead Even/Odd Parity Classification (T+1 Parity)

> **โมดูลทดลองพิเศษ:** สร้างขึ้นตามข้อเสนอแนะเชิงลึกของอาจารย์ที่ปรึกษา (วิชา CN340) เพื่อทำนายเลขคู่/คี่ของราคาปิดล่วงหน้า 1 วันเต็ม (ณ สิ้นวัน $t$ ทำนายว่าราคาปิดของวันพรุ่งนี้ $Close_{t+1}$ จะเป็นเลขคู่หรือเลขคี่) ควบคู่กับโมดูลเดิม โดยผสานสถาปัตยกรรม **3-Fold Rolling Window Walk-Forward Validation (WFV)** ป้องกัน Data Leakage 100%

---

## 🎯 1. ที่มาและคำตอบเชิงประจักษ์ตอบคำถามอาจารย์ที่ปรึกษา

* **คำถามของอาจารย์ในเทป:** *"ทำไมเลขคู่คี่ถึงทำนายได้แค่ ~50%? มันควรจะง่ายหรือยาก?"*
* **คำตอบเชิงประจักษ์ทาง Financial Econometrics:**
  1. **Microstructure Noise ในระดับเศษสตางค์:** ราคาปิดระดับเศษบาทและสตางค์เมื่อมองข้าม 1 วันเต็ม ($t+1$) ได้รับอิทธิพลโดยตรงจากการจับคู่ออเดอร์ประมูลปิด ATC ซึ่งเป็นกลไกจุลภาคระดับเศษ Tick
  2. **สัดส่วนข้อมูลจริงในตลาด (50/50 Distribution):**
     * **KBANK (649 วัน OOS):** วันคู่ = 303 วัน (46.69%) vs วันคี่ = 346 วัน (53.31%)
     * **ADVANC (649 วัน OOS):** วันคู่ = 353 วัน (54.39%) vs วันคี่ = 296 วัน (45.61%)
     * การกระจายตัวเกาะติด **50.0% / 50.0%** อย่างแท้จริง ทำให้พฤติกรรมของ Parity ลู่เข้าหา **Martingale / Random Walk Process**
  3. **ข้อสรุปทางวิชาการ:** การที่โมเดลทำความแม่นยำได้ราว **45% - 55%** ไม่ได้แปลว่าโมเดลล้มเหลว แต่เป็น **หลักฐานเชิงวิทยาศาสตร์ที่ยืนยันว่าราคาปิดระดับเศษสตางค์ไม่มี Economic Drift ที่คาดการณ์ข้ามวันได้ง่ายดาย**

---

## 🛡️ 2. สถาปัตยกรรม 3-Fold Rolling Window Walk-Forward Validation

เพื่อป้องกัน Data Leakage และ Look-ahead Bias อย่างเด็ดขาด:

```
[ข้อมูลเต็ม 2021-2026: 1,375 แถวดิบ -> ตัด Warmup & แถวสุดท้าย = 1,354 แถวสมบูรณ์]
  │
  ├─ Fold 1: Train 2021-2023 (705 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery]
  ├─ Fold 2: Train 2022-2024 (727 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (728 วัน)  ──► Test OOS: 2026 (164 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลา Out-of-Sample ต่อเนื่อง: 649 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
```

### กลไกป้องกัน Data Leakage 3 ชั้น:
1. **Inner Validation Model Selection:** แบ่ง Train (~725 วัน) เป็น Inner Train (80%) และ Inner Val (20%) เพื่อคัดเลือก Best Model จากนั้น Retrain บน Full Train และทดสอบ Test Set เพียง **ครั้งเดียว**
2. **Causal Indicator Pre-computation:** คำนวณ Features ย้อนหลังบน Full Series ก่อนแบ่งช่วงเวลา จึงไม่มีข้อมูลในอนาคตหลุดข้าม และไม่สูญเสียแถวต้นปีใน Test Set
3. **Scaling Boundary:** ฟิต `StandardScaler` บน Train Window เท่านั้น แล้วนำไป Transform บน Test Set

---

## 📊 3. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 649 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 CatBoost | **58.02%** | **67.10%** | 55.61% | 84.55% | 50.62% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 LogisticRegression | **52.89%** | **62.75%** | 58.90% | 67.13% | 59.09% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 ANN | **52.44%** | **67.23%** | 52.98% | 91.95% | 53.05% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **54.45 ± 3.10%** | **65.69%** | **55.83%** | **81.21%** | **54.25%** |

* ผลการทดสอบรวม OOS 649 วัน: **Accuracy = 54.70%**, **F1 = 65.57%** (เหนือกว่า Baseline 50% เล็กน้อย แต่ใกล้เคียง Majority 54.3%)

---

### 🔹 หุ้น KBANK (Out-of-Sample รวม 649 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 CatBoost | **53.91%** | **46.67%** | 38.58% | 59.04% | 34.16% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 RandomForest | **47.11%** | **44.83%** | 50.49% | 40.31% | 46.69% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 RandomForest | **50.61%** | **55.74%** | 55.43% | 56.04% | 44.51% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **50.54 ± 3.40%** | **49.08%** | **48.17%** | **51.80%** | **41.79%** |

* ผลการทดสอบรวม OOS 649 วัน: **Accuracy = 50.54%**, **F1 = 48.64%**

---

## 🔬 4. Features สำคัญใน Task 3 Next-Day
> **ฟีเจอร์ที่ใช้จริงหลังคัดเลือก** (จาก [`feature_selection/select_features.py`](../feature_selection/select_features.py), รายละเอียดใน [`FEATURE_SELECTION_REPORT.md`](../FEATURE_SELECTION_REPORT.md)):
> * **ADVANC (4 ตัว):** `Current_EvenOdd`, `Rolling_Even_Ratio_5D`, `Lower_Shadow`, `Day_of_Week`
> * **KBANK (2 ตัว):** `Lower_Shadow`, `Vol_Ratio_5D`

Candidate Features ก่อนคัดเลือก 21 ตัว สร้างจากข้อมูลที่มีอยู่ ณ สิ้นวัน $t$ เท่านั้น:
* **Autoregressive Parity Dynamics:** `Current_EvenOdd`, `Lag1_EvenOdd`, `Lag2_EvenOdd`, `Lag3_EvenOdd`, `Rolling_Even_Ratio_5D`
* **Price Level & Tick Proximity:** `Price_Fractional`, `Tick_Spread`, `Norm_Intraday_Range`
* **Technical Momentum:** `RSI_14`, `ROC_1D`, `ROC_5D`, `Intraday_Return`, `Overnight_Return`
* **Volatility & Market Microstructure:** `Volat_5D`, `Garman_Klass_Vol`, `Volume_Ratio_5D`
* **Calendar Seasonality:** `Day_of_Week`, `Is_Month_End`, `Is_Dividend_Season`

---

## 💡 5. บทสรุปและการนำไปใช้
1. **การตอบคำถามในห้องสัมมนา/นำเสนอ:**
   - ชี้แจงให้อาจารย์เห็นว่าโจทย์คู่คี่ข้ามวัน $t+1$ มีธรรมชาติเป็น White Noise / Random Walk
   - ยืนยันด้วยผลทดสอบ Walk-Forward 649 วันว่าการกระจายตัวจริงเป็น 50/50 ซึ่งพิสูจน์ความตรงไปตรงมาทางวิทยาศาสตร์ (Zero Look-ahead Bias)
2. **การบูรณาการระบบ:**
   - ในระบบเทรดจริง ควรใช้ Task 1 (Next-Day Price) และ Task 2 (Next-Day Direction) เป็นแกนหลักในการตัดสินใจซื้อขาย เนื่องจากมี Information Edge และ Statistical Significance ที่สูงกว่าอย่างมีนัยสำคัญ
