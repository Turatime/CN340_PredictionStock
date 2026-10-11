# 🎲 Task 3 (Next-Day): 1-Day Ahead Even/Odd Parity Classification (T+1 Parity)

> **โมดูลทดลองพิเศษ:** สร้างขึ้นตามข้อเสนอแนะเชิงลึกของอาจารย์ที่ปรึกษา (วิชา CN340) เพื่อทำนายเลขคู่/คี่ของราคาปิดล่วงหน้า 1 วันเต็ม (ณ สิ้นวัน $t$ ทำนายว่าราคาปิดของวันพรุ่งนี้ $Close_{t+1}$ จะเป็นเลขคู่หรือเลขคี่) ควบคู่กับโมดูลเดิม โดยผสานสถาปัตยกรรม **3-Fold Rolling Window Walk-Forward Validation (WFV)** ป้องกัน Data Leakage 100%

---

## 🎯 1. ที่มาและคำตอบเชิงประจักษ์ตอบคำถามอาจารย์ที่ปรึกษา

* **คำถามของอาจารย์ในเทป:** *"ทำไมเลขคู่คี่ถึงทำนายได้แค่ ~50%? มันควรจะง่ายหรือยาก?"*
* **คำตอบเชิงประจักษ์ทาง Financial Econometrics:**
  1. **Microstructure Noise ในระดับเศษสตางค์:** ราคาปิดระดับเศษบาทและสตางค์เมื่อมองข้าม 1 วันเต็ม ($t+1$) ได้รับอิทธิพลโดยตรงจากการจับคู่ออเดอร์ประมูลปิด ATC ซึ่งเป็นกลไกจุลภาคระดับเศษ Tick
  2. **สัดส่วนข้อมูลจริงในตลาด (50/50 Distribution):**
     * **KBANK (642 วัน OOS):** วันคู่ = 313 วัน (48.75%) vs วันคี่ = 329 วัน (51.25%)
     * **ADVANC (642 วัน OOS):** วันคู่ = 351 วัน (54.67%) vs วันคี่ = 291 วัน (45.33%)
     * การกระจายตัวใกล้ **50% / 50%** ทำให้พฤติกรรมของ Parity ลู่เข้าหา **Martingale / Random Walk Process**
  3. **ข้อสรุปทางวิชาการ:** การที่โมเดลทำความแม่นยำได้ราว **45% - 55%** ไม่ได้แปลว่าโมเดลล้มเหลว แต่เป็น **หลักฐานเชิงวิทยาศาสตร์ที่ยืนยันว่าราคาปิดระดับเศษสตางค์ไม่มี Economic Drift ที่คาดการณ์ข้ามวันได้ง่ายดาย**

---

## 🛡️ 2. สถาปัตยกรรม 3-Fold Rolling Window Walk-Forward Validation

เพื่อป้องกัน Data Leakage และ Look-ahead Bias อย่างเด็ดขาด:

```
[ข้อมูลเต็ม 2021-2026: 1,368 แถวดิบ -> ตัด Warmup & แถวสุดท้าย = 1,347 แถวสมบูรณ์]
  │
  ├─ Fold 1: Train 2021-2023 (700 วัน)  ──► Test OOS: 2024 (243 วัน) [สภาวะ Post-COVID Recovery]
  ├─ Fold 2: Train 2022-2024 (722 วัน)  ──► Test OOS: 2025 (242 วัน) [สภาวะ Bear to Bull Transition]
  └─ Fold 3: Train 2023-2025 (723 วัน)  ──► Test OOS: 2026 (157 วัน) [สภาวะ High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลา Out-of-Sample ต่อเนื่อง: 642 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
```

### กลไกป้องกัน Data Leakage 3 ชั้น:
1. **Inner Validation Model Selection:** แบ่ง Train (~725 วัน) เป็น Inner Train (80%) และ Inner Val (20%) เพื่อคัดเลือก Best Model จากนั้น Retrain บน Full Train และทดสอบ Test Set เพียง **ครั้งเดียว**
2. **Causal Indicator Pre-computation:** คำนวณ Features ย้อนหลังบน Full Series ก่อนแบ่งช่วงเวลา จึงไม่มีข้อมูลในอนาคตหลุดข้าม และไม่สูญเสียแถวต้นปีใน Test Set
3. **Scaling Boundary:** ฟิต `StandardScaler` บน Train Window เท่านั้น แล้วนำไป Transform บน Test Set

---

## 📊 3. ผลการทดสอบ 3-Fold Walk-Forward Validation (Benchmark Results)

> ข้อมูลปี 2024 เดิมมีแท่งค้างจาก Yahoo (Volume = 0, ราคาเท่าวันก่อน) KBANK 75 วัน / ADVANC 54 วัน ซ่อมด้วยราคาจริงจาก TradingView แล้ว (`data/fill_stale_bars.py`) และลบวันหยุด SET 7 วันในปี 2026 ตัวเลขด้านล่างเทรนใหม่บนข้อมูลที่ซ่อมแล้ว

### 🔹 หุ้น ADVANC (Out-of-Sample รวม 642 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 CatBoost | **53.91%** | **63.64%** | 53.26% | 79.03% | 51.03% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 SVM | **57.02%** | **68.29%** | 60.87% | 77.78% | 59.50% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 RandomForest | **55.41%** | **69.03%** | 54.55% | 93.98% | 52.87% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **55.45 ± 1.56%** | **66.99%** | **56.23%** | **83.60%** | **54.47%** |

* ผลการทดสอบรวม OOS 642 วัน: **Accuracy = 55.45%**, **F1 = 66.82%**

---

### 🔹 หุ้น KBANK (Out-of-Sample รวม 642 วันเทรด: 2024 - 2026)
| Fold / ช่วงเวลา | สภาวะตลาด | โมเดลผู้ชนะ (Inner Val) | Test Acc (%) | F1-Score (%) | Precision (%) | Recall (%) | Naive Majority (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 1 (2024)** | Recovery & Inflation Shock | 🏆 CatBoost | **43.62%** | **49.07%** | 38.82% | 66.67% | 40.74% |
| **Fold 2 (2025)** | Bear to Bull Transition | 🏆 RandomForest | **47.52%** | **41.47%** | 50.56% | 35.16% | 52.89% |
| **Fold 3 (2026)** | High Interest & Late Bull | 🏆 RandomForest | **53.50%** | **51.66%** | 60.00% | 45.35% | 54.78% |
| **⭐ Mean ± Std** | **ภาพรวม 3 สภาวะตลาด** | **Adaptive Winner** | **48.22 ± 4.98%** | **47.40%** | **49.80%** | **49.06%** | **49.47%** |

* ผลการทดสอบรวม OOS 642 วัน: **Accuracy = 47.51%**, **F1 = 47.10%**

---

## 🔬 4. Features สำคัญใน Task 3 Next-Day
> **ฟีเจอร์ที่ใช้จริงหลังคัดเลือก** (จาก [`feature_selection/select_features.py`](../feature_selection/select_features.py), รายละเอียดใน [`FEATURE_SELECTION_REPORT.md`](../FEATURE_SELECTION_REPORT.md)):
> * **ADVANC (5 ตัว):** `Lag1_EvenOdd`, `Lag2_EvenOdd`, `Lag3_EvenOdd`, `Rolling_Even_Ratio_5D`, `Lower_Shadow`
> * **KBANK (7 ตัว):** `Price_Fractional`, `Tick_Spread`, `Lower_Shadow`, `Vol_Ratio_5D`, `Day_of_Week`, `Is_Friday`, `Is_Month_End`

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
   - ยืนยันด้วยผลทดสอบ Walk-Forward 642 วันว่าการกระจายตัวจริงเป็น 50/50 ซึ่งพิสูจน์ความตรงไปตรงมาทางวิทยาศาสตร์ (Zero Look-ahead Bias)
2. **การบูรณาการระบบ:**
   - ในระบบเทรดจริง ควรใช้ Task 1 (Next-Day Price) และ Task 2 (Next-Day Direction) เป็นแกนหลักในการตัดสินใจซื้อขาย เนื่องจากมี Information Edge และ Statistical Significance ที่สูงกว่าอย่างมีนัยสำคัญ
