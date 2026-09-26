# รายงานสรุปการออกแบบและพัฒนาระบบ Machine Learning ซื้อขายหุ้น
**วิชา CN340: Machine Learning**  
**เป้าหมาย:** สรุปโครงสร้างระบบ, การจัดการข้อมูล, การคัดเลือกฟีเจอร์ (Feature Selection), และผลการทดสอบโมเดลตามหลักการทางทฤษฎีในห้องเรียน

---

### 1. Input: ข้อมูลเป็นยังไง?

* **ลักษณะข้อมูล:** ข้อมูลราคาหุ้นรายวัน (**Daily OHLCV**) ของหุ้น 2 ตัวในตลาดหลักทรัพย์แห่งประเทศไทย (SET) ได้แก่ **KBANK** (กลุ่มธนาคารพาณิชย์) และ **ADVANC** (กลุ่มสื่อสารโทรคมนาคม)
* **ช่วงเวลาของชุดข้อมูล:** ตั้งแต่วันที่ **2021-01-01 ถึง 2026-08-31** (ครอบคลุม ~1,350+ วันทำการ)
* **ธรรมชาติและคุณลักษณะของข้อมูล:**
  * เป็น **Time-Series Tabular Data** ที่มีลำดับเวลาแน่นอน (Strict Sequential Order) ข้อมูลในอดีตส่งผลต่อปัจจุบัน
  * มีความผันผวนสูง (High Volatility) และมีสัดส่วนสัญญาณรบกวนต่อสัญญาณจริงสูง (High Noise-to-Signal Ratio)
  * เป็นข้อมูลแบบ **Non-Stationary** (ค่าเฉลี่ยและสถิติมีความแปรปรวนเปลี่ยนไปตามกาลเวลาและสภาวะตลาด)

---

### 2. การจัดการข้อมูล (Data Processing) จัดการแต่ละ Field ยังไง?

| Field ดิบ | การจัดการและแปลงสภาพ (Data Transformation) | เหตุผลทาง Machine Learning / สถิติ |
| :--- | :--- | :--- |
| **`Date`** | แปลงเป็น `pd.to_datetime` และทำการเรียงลำดับเวลา (Chronological Sort) ห้ามสลับแถวเด็ดขาด พร้อมสกัด Calendar Features เช่น วันในสัปดาห์ (`Day_of_Week`), เดือน (`Month`) | ตลาดหุ้นมีพฤติกรรมตามรอบปฏิทิน (Calendar Anomalies) เช่น *Monday Effect* (วันจันทร์มักมีความผันผวนหลังหยุดเสาร์-อาทิตย์) หรือ *Window Dressing* ในช่วงสิ้นไตรมาส |
| **`Close`, `Open`, `High`, `Low`** | **ไม่นำราคาสัมบูรณ์ (Absolute Price) มาใส่เป็น Input โดยตรง** แต่แปลงเป็น:<br>1. **Log Return:** $\ln(P_t / P_{t-1})$<br>2. **Intraday Return:** $(Close - Open) / Open$<br>3. **Overnight Gap:** $(Open_t - Close_{t-1}) / Close_{t-1}$<br>4. **Candle Shadows:** อัตราส่วนไส้เทียนบน/ล่างเทียบกับขนาดตัวเทียน | ราคาสัมบูรณ์ไม่คงที่ (Non-Stationary) หากหุ้นขึ้นทำจุดสูงสุดใหม่ (All-Time High) โมเดลจะไม่เคยเห็นราคานั้นมาก่อนใน Train set การแปลงเป็นผลตอบแทน (Returns) และสัดส่วน (Ratios) ช่วยทำให้ข้อมูลเป็น Stationary และอิสระจากระดับราคา |
| **`Volume`** | แปลงเป็น **Volume Ratio 5D:** $Volume_t / SMA(Volume, 5)$ และ **Log-Volume Return** | ปริมาณการซื้อขายดิบมีสเกลหลักสิบล้านหุ้น หากไม่สเกลจะกลายเป็น Extreme Outlier ในวันที่เกิดบิ๊กล็อตหรือข่าวสำคัญ ซึ่งจะบิดเบือนการคำนวณค่าน้ำหนักของโมเดล |
| **Missing Values / วันหยุด** | ตรวจสอบช่องว่างปฏิทินวันหยุดตลาด (Trading Calendar Gaps) หากมี Missing Values ใช้วิธี **Forward-fill (คัดลอกค่าล่าสุดในอดีต)** หรือตัดแถวทิ้งอย่างเคร่งครัด | **ห้ามใช้ Backward-fill หรือ Mean Imputation ข้ามเวลาเด็ดขาด** เพื่อป้องกันไม่ให้ข้อมูลจากอนาคตรั่วไหลเข้ามาในอดีต (Strict Zero Lookahead Bias) |

---

### 3. Normalization (การปรับสเกลข้อมูล)

อ้างอิงตามสไลด์บรรยายหัวข้อ **Data Normalization**:

* **วิธีที่เลือกใช้:** **Z-Score Standardization** 
  $$\displaystyle x' = \frac{x - \mu}{\sigma}$$
  ผ่านคลาส `StandardScaler` ของ scikit-learn
* **เหตุผลที่เลือก Z-Score แทน Min-Max:**
  * **Min-Max Scaling ($[0, 1]$)** มีจุดอ่อนร้ายแรงกับตลาดหุ้น หากในอนาคตราคาหรืออินดิเคเตอร์เกิดความผันผวนหลุดกรอบ $x_{max}$ ข้อมูลจะเพี้ยนหลุดนอกช่วง $[0, 1]$
  * **Z-Score** มีความทนทานต่อ Outlier มากกว่า และปรับจุดกึ่งกลางข้อมูลให้เป็น 0 ($\mu=0, \sigma=1$) ซึ่งสอดคล้องกับพฤติกรรมของ Loss Function ใน **Neural Network (ANN / Backpropagation)** และโมเดล Gradient Descent / Margin Classifier (SVM, Logistic Regression) ทำให้การหาคำตอบลู่เข้าสู่ Optimal Point ได้รวดเร็วและแม่นยำ
* **กฎเหล็กป้องกัน Data Leakage (ตามสไลด์บรรยาย):**
  > **"Fit scaler on training data only"**
  > ในโค้ดไปป์ไลน์ เราจะสั่ง `scaler.fit(X_train)` เท่านั้น แล้วนำค่าสถิติ $\mu, \sigma$ ของอดีตไปใช้คำนวณ `transform(X_val)` และ `transform(X_test)` โดยชุดทดสอบจะไม่เคยถูกนำมาคำนวณหาค่าเฉลี่ยร่วมเลยแม้แต่จุดเดียว

---

### 4. Input ที่เอามา จะเอามาทุกตัวไหม? $\rightarrow$ ทำไมต้อง Feature Selection?

* **คำตอบ:** **"ไม่เอามาทุกตัวเด็ดขาด (No)"**
* **เหตุผล:**
  1. **Curse of Dimensionality (คำสาปของมิติข้อมูล):** ยิ่งใส่ตัวแปรมาก มิติของ Features Space จะกว้างขึ้นแบบทวีคูณ ส่งผลให้จำนวนข้อมูลที่มี (~1,350 วัน) เบาบางเกินไปจนโมเดลไม่สามารถหา Pattern ที่แท้จริงได้
  2. **Multicollinearity (ปัญหาตัวแปรซ้ำซ้อน):** อินดิเคเตอร์ทางเทคนิคหลายตัว เช่น `SMA_5`, `EMA_5`, `WMA_5` หรือ `Close` วิ่งแทบจะทับกัน 99% การใส่เข้าไปพร้อมกันทำให้เมทริกซ์ผกผันคำนวณค่าน้ำหนักผิดพลาดและโมเดลแปรปรวนสูง
  3. **Overfitting (การจำ Noise แทนที่จะจับ Signal):** หากใส่ตัวแปรที่ไม่เกี่ยวข้องเข้าไป โมเดลจะพยายามเชื่อมโยง Noise แบบบังเอิญ (Spurious Correlation) ทำให้คะแนนช่วง Train สูงลิบ แต่พอไปทดสอบบน Out-of-Sample จริง คะแนนจะร่วงลงฮวบ

---

### 5. Feature Selection: Forward & Backward Algorithm

#### 5.1 Sequential Forward Selection (SFS) — "การคัดเลือกแบบก้าวไปข้างหน้า"
* **แนวคิดเชิงอุปมา:** เหมือน **"การจัดทีมฟุตบอลจากศูนย์"** (เริ่มต้นจากไม่มีใครในทีมเลย $\emptyset$)
  * **รอบที่ 1:** ทดสอบผู้เล่นทุกคนแบบเดี่ยวๆ ดูว่าใครลงเล่นคนเดียวแล้วยิงประตูได้เยอะที่สุด $\rightarrow$ หุ้น KBANK พบว่า `Intraday_Return` ตัวเดียวทำความแม่นยำได้ **64.29%** $\rightarrow$ ดึงเข้าทีมเป็นตัวหลักตัวแรก
  * **รอบที่ 2:** ลองเอาคนที่ 1 ไปจับคู่กับคนที่เหลือทีละคน (`Intraday_Return` + `RSI`, `Intraday_Return` + `MACD`, ...) คู่ไหนทำคะแนนพุ่งขึ้นสูงสุด $\rightarrow$ ดึงคนนั้นเข้าทีม
  * **รอบถัดๆ ไป:** เพิ่มทีละตัวไปเรื่อยๆ จนกระทั่งคะแนนเริ่ม **"คงที่" (Plateau)** หรือเริ่ม **"ดรอปลง"** เพราะเริ่มมีตัวถ่วง $\rightarrow$ หยุดทันที!

#### 5.2 Sequential Backward Elimination (SBE) — "การคัดออกแบบย้อนกลับ"
* **แนวคิดเชิงอุปมา:** เหมือน **"การคัดคนออกจากห้องสัมมนา"** (เริ่มต้นจากมีฟีเจอร์ครบหมดทุกตัว เช่น 17 ตัว)
  * **รอบที่ 1:** ลองตัดออกทีละ 1 ตัว ดูว่าถ้าตัดตัวไหนออกแล้วคะแนนรวมของระบบยังดีเท่าเดิม หรือดีขึ้นกว่าเดิม (เพราะตัวนั้นเป็นขยะ/Noise) $\rightarrow$ ตัดทิ้ง เหลือ 16 ตัว
  * **รอบถัดๆ ไป:** ตัดออกทีละตัว จนกระทั่งถ้าตัดออกอีกตัวหนึ่งแล้ว คะแนนร่วงฮวบ (Performance Drop) $\rightarrow$ หยุดทันที! ได้ชุดฟีเจอร์ที่กระชับและทรงพลังที่สุด (Parsimonious Model)

#### 5.3 ผลการทดลองจริง: Features Efficiency Curve
จากการรันสคริปต์ `run_feature_selection.py` บนข้อมูลจริงของหุ้น **KBANK** ผลลัพธ์ที่ได้แสดงเส้นทางของความแม่นยำอย่างชัดเจน:

```
[KBANK] Forward Selection Trajectory:
Step  1: Added Intraday_Return       --> Val Acc = 64.29%
Step  6: Added MACD_Hist             --> Val Acc = 65.93%
Step  7: Added Lag1_Return           --> Val Acc = 67.03%
Step 10: Added RSI_14                --> Val Acc = 68.13% 🌟 [Plateau Peak: จุดประสิทธิภาพสูงสุด!]
Step 11: Added Spread_VWAP           --> Val Acc = 68.13% (คะแนนคงที่ Plateau)
Step 12: Added ROC_3D                --> Val Acc = 67.58% (เริ่มลดลง)
Step 15: Added ROC_1D                --> Val Acc = 65.38% ⚠️ [Overfitting: Noise เริ่มดึงคะแนนร่วง]
Step 17: ใส่ครบทุกตัว (All Features)  --> Val Acc = 64.84%
```

> **ข้อสรุปสำคัญเรื่อง "Features Efficiency":**
> ผลการทดลองพิสูจน์ให้เห็นเชิงประจักษ์ว่า **การใช้เพียง 10 Features ให้ความแม่นยำสูงที่สุดถึง 68.13%** แต่หากฝืนใส่ครบทั้ง 17 Features ความแม่นยำกลับลดลงเหลือ **64.84%** นี่คือหลักฐานชัดเจนว่าการทำ Feature Selection ช่วยตัด Noise และเพิ่ม Efficiency ของโมเดลได้อย่างแท้จริง

---

### 6. Model Selection: กฎ "3 Algorithms ต่อ 1 งาน และบังคับ Neural Network (ANN)"

ตามข้อกำหนดของรายวิชา แต่ละ Task มีการเลือกใช้และเปรียบเทียบ **3 Algorithms** โดย **บังคับให้มี Neural Network (ANN) 1 ตัว** เพื่อครอบคลุม 3 ตระกูลหลักของ Machine Learning:

| งาน (Task) | โมเดลที่ 1: Neural Network (บังคับ) | โมเดลที่ 2: Tree Ensemble (SOTA) | โมเดลที่ 3: Linear / Margin | Baseline สำหรับเปรียบเทียบ |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1: ทำนายราคา (Price / Regression)** | **ANN (MLPRegressor)** | **CatBoost** (หรือ RandomForest) | **Ridge Regression** | Naive (No-Change Persistence) |
| **Task 2: ทิศทางขึ้น/ลง (Direction / Binary)** | **ANN (MLPClassifier)** | **CatBoost** (หรือ RandomForest) | **Logistic Regression** | Random 50/50 Baseline (50.0%) |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **ANN (MLPClassifier)** | **CatBoost** | **SVM (Support Vector Machine)** | Random 50/50 Baseline (50.0%) |

*หมายเหตุ:* ในโค้ดไปป์ไลน์ได้รันเปรียบเทียบเพิ่มเติมกับ XGBoost และ Stacking Ensemble เพื่อให้เห็นภาพพัฒนาการของผลการทดลองอย่างครบถ้วน

---

### 7. การแบ่ง Test Case / Validation (Evaluation Split & 3-Fold Walk-Forward)

ตามหลักการของ Time-Series Financial Machine Learning **ห้ามทำการสุ่มแถว (Random Shuffle K-Fold)** โดยเด็ดขาด เพราะจะเกิด Data Leakage และ Look-ahead Bias ระบบจึงใช้มาตรฐาน **3-Fold Rolling Window Walk-Forward Validation (WFV)** จำลองการเทรดจริงต่อเนื่อง 3 ปีเต็ม:

```
[ข้อมูลเต็ม 2021-2026: ~1,375 วันทำการ]
  ├─ Fold 1: Train 2021-2023 (~705 วัน) ──► Test Out-of-Sample: 2024 (243 วัน) [Post-COVID & Inflation]
  ├─ Fold 2: Train 2022-2024 (~727 วัน) ──► Test Out-of-Sample: 2025 (242 วัน) [Transition & Steady Expansion]
  └─ Fold 3: Train 2023-2025 (~728 วัน) ──► Test Out-of-Sample: 2026 (164-165 วัน) [High Interest & Late Bull]
  ───────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลา Out-of-Sample จริงต่อเนื่อง: 649 - 650 วันเทรด (2024 - 2026) ไร้รอยต่อ
```

#### กลไกป้องกัน Data Leakage และ Look-ahead Bias 3 ชั้น:
1. **Inner Validation Model Selection:** ในแต่ละ Fold แบ่ง Train (~725 วัน) เป็น Inner Train (80%) และ Inner Val (20%) เพื่อคัดเลือก Best Model จากนั้น Retrain บน Full Train และทดสอบ Test Set เพียง **ครั้งเดียว**
2. **Causal Indicator Pre-computation:** คำนวณ Features ย้อนหลังบน Full Series ก่อนแบ่งช่วงเวลา จึงไม่มีข้อมูลในอนาคตหลุดข้าม และไม่สูญเสียแถวต้นปีใน Test Set
3. **Scaling Boundary:** ฟิต `StandardScaler` บน Train Window เท่านั้น แล้วนำไป Transform บน Test Set

---

### 8. แผนผังและ Visualizations ที่พร้อมใช้แสดงผล

รูปภาพผลการทดลองทั้งหมดถูกบันทึกไว้ในโฟลเดอร์ `plots/` ของแต่ละ Task:

1. **Features Efficiency Curves (Forward Selection vs Backward Elimination):**
   * แต่ละ Task มีสคริปต์ `run_feature_selection.py` แยกอิสระเฉพาะงานของตนเอง
   * `task1_price/plots/KBANK_feature_selection_efficiency.png` (วัดด้วย RMSE เป็นบาท)
   * `task2_direction/plots/KBANK_feature_selection_efficiency.png` (วัดด้วย Accuracy %)
   * `task3_evenodd/plots/KBANK_feature_selection_efficiency.png` (วัดด้วย Accuracy %)
2. **Model Benchmark Comparisons (เปรียบเทียบทุกโมเดล พร้อมเส้นประ Random 50/50 Baseline):**
   * `task1_price/plots/KBANK_model_comparison.png`
   * `task2_direction/plots/KBANK_model_comparison.png`
   * `task3_evenodd/plots/KBANK_model_comparison.png`
3. **Confusion Matrix & Win Rate Reports (ระบุ Accuracy, Precision, Recall, F1-Score, และ Win Rate ชัดเจน):**
   * `task2_direction/plots/KBANK_cm_direction.png`
   * `task3_evenodd/plots/KBANK_cm_evenodd.png`
4. **Actual vs Predicted Price with Error Ribbon:**
   * `task1_price/plots/KBANK_actual_vs_pred_price.png`
   * `task1_price/plots/ADVANC_actual_vs_pred_price.png`

---

### 9. การวิเคราะห์ระดับสูงตามมาตรฐาน Financial Machine Learning (Quants Integration)

เพื่อยกระดับโครงงานให้ตอบโจทย์การประยุกต์ใช้งานจริงในกองทุนเชิงปริมาณ (Quant Hedge Funds) แต่ละ Task ได้ติดตั้งสคริปต์ `analyze_backtest_errors.py` ประจำโฟลเดอร์เพื่อวิเคราะห์ 3 มิติสำคัญ:

#### 9.1 Selective Trading (Confidence Filtering) — "กรองวัน Sideways Noise"
* **หลักการ:** ในตลาดจริงการเทรดทุกวันจะเสียค่าคอมมิชชันและเสี่ยงโดน Whipsaw ในวันไร้ทิศทาง ($0.40 < P < 0.60$) โดยในตลาดหลักทรัพย์แห่งประเทศไทย (SET) บัญชีเงินสด (Cash Account) ของนักลงทุนทั่วไปไม่สามารถทำการขายชอร์ต (Naked Shorting) ได้ ระบบจึงใช้กลยุทธ์ **Long-Only with Cash Exit** กล่าวคือ:
  * **BUY (LONG):** เข้าซื้อเมื่อความมั่นใจของโมเดลสูงเด่นชัด $P(\text{Up}) \ge 0.60$ (และผลตอบแทนคาดหวังสูงกว่า Hurdle Rate)
  * **HOLD / EXIT (100% CASH):** ถือเงินสดเมื่อความมั่นใจต่ำ ($0.40 < P < 0.60$) หรือมีสัญญาณขาลง ($P \le 0.40$) เพื่อหลีกเลี่ยงต้นทุนค่าคอมมิชชั่นและการขาดทุน
* **ผลลัพธ์บนชุดทดสอบ (Retrospective Diagnostic):**
  * **ADVANC:** Win Rate ของการเปิดสถานะเพิ่มขึ้นจาก 67.57% สู่ **73.44%** 🚀 (เมื่อ Confidence $\ge 60\%$)
  * **KBANK:** Win Rate ของการเปิดสถานะเพิ่มขึ้นจาก 69.73% สู่ **73.98%** 🚀 (เมื่อ Confidence $\ge 65\%$)
* **ข้อกำหนด Hurdle Rate เพื่อความอยู่รอดจริง:**
  * ต้นทุนความเสียดทานจริง (Transaction Friction) ไป-กลับ อยู่ที่ **~0.62% (ADVANC)** และ **~0.74% (KBANK)** (ค่าคอมมิชชั่น $0.336\%$ รวมภาษี + Slippage 1-2 Ticks)
  * ระบบจึงต้องกำหนด Hurdle ขั้นต่ำไว้ที่ **$\ge 0.80\%$** เพื่อให้แน่ใจว่ากำไรคาดหวังครอบคลุมต้นทุนจริงทั้งหมด ไม่เปิดเทรดในสัญญาณที่กำไรคาดหวังต่ำกว่าต้นทุน


#### 9.2 Calendar Anomalies & Dividend Effects — "ฤดูกาลปันผลและรอบปฏิทินตลาดหุ้นไทย"
* **Dividend Season (ก.พ.-เม.ย. และ ส.ค.-ก.ย.):** ช่วงขึ้นเครื่องหมาย XD มีแรงเก็งกำไรรับปันผลล่วงหน้าและการ Dilute ของราคาอย่างเป็นระบบ โมเดลทำนายทิศทางได้แม่นยำสูงถึง **73.42% – 75.95%**
* **Monday Effect (Sentiment Reset):** วันจันทร์มักมีความเคลื่อนไหวของราคาที่ชัดเจนหลังหยุดเสาร์-อาทิตย์ ทำนายทิศทางได้แม่นยำถึง **75.68% – 78.38%**
* **Friday Risk-Off:** สถาบันขายลดความเสี่ยงก่อนวันหยุดสุดสัปดาห์
* **Month-End Window Dressing:** ช่วงสิ้นเดือน (วันที่ $\ge 25$) กองทุนทำราคาปิดงบส่งผลให้ Noise ระยะสั้นเพิ่มขึ้น

#### 9.3 Diagnostic Error Analysis — "การจำแนกสาเหตุความผิดพลาดรายวัน"
* สคริปต์ `analyze_backtest_errors.py` ตรวจสอบข้อสอบ Test Set ทีละวัน และระบุสาเหตุข้อผิดพลาด:
  * **Sideways Noise ($|\text{Return}| < 0.3\%$):** เป็นสาเหตุหลักของการทายผิด (คิดเป็น ~47% – 60% ของวันที่ทายผิดทั้งหมด) ซึ่งระบบ Selective Trading สามารถกรองทิ้งได้
  * **Reversal Gap (16:00 - 16:30 น.):** การกระโดดของราคาช่วงประมูล ATC สวนทางกับ intraday return (~14% – 24%)
  * **High Volatility Spillover & Dividend Distortion:** ความผันผวนผิดปกติช่วงบ่าย
* ส่งออกผลวิเคราะห์รายวันเป็นไฟล์ CSV ละเอียดในแต่ละงาน: `task1_price/backtest/`, `task2_direction/backtest/`, `task3_evenodd/backtest/`

---

### 10. การวินิจฉัยและตัดสัญญาณรบกวนเชิงลึก (Feature Noise Auditing & Pruning)

เพื่อให้ได้คะแนนการทำนายดีที่สุดบนชุดทดสอบจริง (Out-of-Sample Test Set) โดยปราศจาก **Data Leakage** และ **Overfitting** จึงได้นำระเบียบวิธีคัดกรอง Noise 4 ระดับมาประยุกต์ใช้ผ่าน [audit_feature_noise.py](file:///Users/timemy/Desktop/CN340/Stock%20trading/audit_feature_noise.py):

#### 10.1 ผลการวินิจฉัย Noise และการตัดฟีเจอร์ซ้ำซ้อน
1. **Multicollinearity Removal ($|r| \ge 0.85$):**
   * ตัด `Parkinson_Vol` และ `Intraday_Range` ที่มีความสัมพันธ์ซ้ำซ้อน $100\%$ ($r=1.000$) กับตัวแปรความผันผวนอื่น
   * ตัด `CCI_20` ($r=0.978$ กับ `BB_PercentB`) และ `Stoch_D` ($r=0.899$ กับ `Stoch_K`) ในงานทำนายทิศทาง
2. **Leave-One-Out (Drop-Column) Degradation Test:**
   * ตัวแปรที่เมื่อตัดออกแล้วทำให้ Validation Error ลดลงอย่างชัดเจน (Harmful Noise) เช่น `ATR_14` ใน Task 1 และ `Intraday_Range` ใน Task 2 & 3 ถูกตัดออกอย่างเป็นระบบ
3. **ตารางสรุปผลการทดสอบอย่างเป็นทางการ: 3-Fold Walk-Forward Validation (649 – 650 วันเทรด Out-of-Sample):**

##### 🔹 กลุ่มที่ 1: Same-Day Tasks (Benchmark: ราคาปิดเมื่อวาน + ราคาเปิดเช้าวันนี้ ทำนายราคาปิด 16:30 น.)
> 💡 **หมายเหตุทางเทคนิคและสุขอนามัยข้อมูล (Data Hygiene Note):**  
> * ตัวแปร `Price_1600` ในโค้ดนิยามจากราคาปิดวันก่อนหน้า (`Close.shift(1)`) ร่วมกับราคาเปิดเช้าวันนี้ (`Open`) เพื่อเป็นเกณฑ์ Benchmark เชิงทดลอง มิใช่ Intraday Feed สด  
> * ความแม่นยำ ~62–70% ใน Same-Day ได้รับอิทธิพลจาก Overnight Gap ซึ่งสะท้อนการแกว่งตัวระหว่างวัน แต่ไม่สามารถนำมาตั้งคำสั่งซื้อขายจริงที่ราคาปิดได้ (Strategy Leakage)  
> * **Task 3 (Even/Odd):** ข้อมูลในอดีตเป็น Dividend-Adjusted Price ทำให้ทศนิยมไม่ใช่ราคา Tick บนกระดาน SET แบบดิบ ผลการทดสอบจึงเป็นหลักฐานเชิงประจักษ์ (Academic Null Hypothesis Test) ว่าราคาปิดระดับเศษสตางค์เป็น Pure Microstructure Noise และไม่ได้ถูกนำมาใช้เปิดสถานะในระบบเทรดจริง

| โจทย์ (Task) | หุ้น | Baseline เปรียบเทียบ | โมเดลชนะเลิศ (Adaptive WFV) | ผลการทดสอบเฉลี่ย (Mean ± Std) | ไฮไลท์เชิงปริมาณ & ข้อค้นพบทางสถิติ |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Task 1: ราคาปิด (Price Regression)** | **ADVANC** | Naive RMSE: 3.659 บ. | 🏆 **RandomForest / Ridge** | **RMSE: 3.299 ± 0.98 บ.** (MAE: 2.432 บ.) | เอาชนะ Naive RMSE ได้ +0.35 บ. (Direction Acc pooled = 62.92%) |
| **Task 1: ราคาปิด (Price Regression)** | **KBANK** | Naive RMSE: 1.967 บ. | 🏆 **Ridge / CatBoost** | **RMSE: 1.655 ± 0.79 บ.** (MAE: 1.194 บ.) | เอาชนะ Naive RMSE ได้ +0.28 บ. (Direction Acc pooled = 65.85%) |
| **Task 2: ทิศทางราคา (Direction)** | **ADVANC** | Majority Baseline: 59.1% | 🏆 **Stacking / XGBoost** | **Acc: 65.94 ± 9.46%** (F1: 53.88%) | Pooled Acc = 66.15% ใกล้เคียงกับ Benchmark ของ Open Gap Sign (66.01%) |
| **Task 2: ทิศทางราคา (Direction)** | **KBANK** | Majority Baseline: 58.0% | 🏆 **RandomForest / XGBoost** | **Acc: 69.43 ± 8.42%** (F1: 61.62%) | Pooled Acc = 69.85% ใกล้เคียงกับ Benchmark ของ Open Gap Sign (68.49%) |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **ADVANC** | Random 50% / Majority: 54.2% | 🏆 **CatBoost / ANN** | **Acc: 48.98 ± 5.37%** (F1: 57.03%) | Pooled Acc = 48.46% ต่ำกว่า Random 50/50 เล็กน้อย (-1.54%) ยืนยัน Microstructure Noise |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **KBANK** | Random 50% / Majority: 41.7% | 🏆 **ANN / XGBoost / RF** | **Acc: 48.06 ± 0.86%** (F1: 41.95%) | Pooled Acc = 48.15% ต่ำกว่า Random 50/50 เล็กน้อย (-1.85%) ยืนยัน Microstructure Noise |

##### 🔹 กลุ่มที่ 2: Next-Day Tasks (ระบบเทรดจริง: พยากรณ์ล่วงหน้า 1 วันทำการเต็ม $T+1$ อิง Daily Bar สิ้นวัน $t$)
> 🛡️ **การประเมินผลเชิงปริมาณขั้นสูง (Advanced Econometric & Risk Evaluation):**  
> * **Balanced Accuracy & AUC:** โมเดลทิศทาง Next-Day มี Balanced Accuracy อยู่ที่ 50.0% – 51.5% และ ROC-AUC อยู่ที่ 0.48 – 0.52 ยืนยันว่าไม่มีความได้เปรียบเหนือบังเอิญอย่างมีนัยสำคัญ ($p > 0.05$ เทียบกับ Majority Baseline)  
> * **Out-of-Sample Return $R^2$:** อยู่ในช่วง $-0.39$ ถึง $+0.006$ สะท้อนทฤษฎี Efficient Market Hypothesis (Weak-form EMH)  
> * **Friction Hurdle Gate ($\ge 0.80\%$):** หากเปิดออเดอร์ทุกวันจะขาดทุนจากค่าคอมฯ และ Slippage เฉลี่ย -0.75% ถึง -1.00% ต่อเทรด ระบบจึงกำหนด Hurdle เพื่อ **HOLD เงินสด 100% (Capital Preservation)** รักษาระดับ Max Drawdown = 0.00% ปกป้องเงินทุน 1,000,000 บาท

| โจทย์ (Task) | หุ้น | Baseline เปรียบเทียบ | โมเดลชนะเลิศ (Adaptive WFV) | ผลการทดสอบเฉลี่ย (Mean ± Std) | ไฮไลท์เชิงปริมาณ & ข้อค้นพบทางสถิติ |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Task 1: ราคาปิด T+1 (Price)** | **ADVANC** | Naive RMSE: 3.662 บ. | 🏆 **RandomForest / Ridge** | **RMSE: 3.711 ± 1.089 บ.** (MAE: 2.708 บ.) | Pooled RMSE ใกล้เคียง Naive (-0.05 บ.) ทำนายราคาข้ามคืนยากกว่า Same-Day อย่างมีนัยสำคัญ |
| **Task 1: ราคาปิด T+1 (Price)** | **KBANK** | Naive RMSE: 1.969 บ. | 🏆 **RandomForest** | **RMSE: 1.973 ± 0.670 บ.** (MAE: 1.386 บ.) | Pooled RMSE แทบเท่า Naive (-0.004 บ.) ใกล้เคียง Random Walk บนขอบฟ้าเวลา T+1 |
| **Task 2: ทิศทาง T+1 (Direction)** | **ADVANC** | Majority Baseline: 59.2% | 🏆 **RandomForest** | **Acc: 57.49 ± 7.73%** (F1: 14.64%) | 🔴 เกิด Class Collapse (ทาย Up เพียง 8-10% ของวัน) Fold 3 ได้ 50.0% ต่ำกว่า Majority Baseline (54.3%) |
| **Task 2: ทิศทาง T+1 (Direction)** | **KBANK** | Majority Baseline: 57.9% | 🏆 **ANN / RF / LogReg** | **Acc: 56.43 ± 1.08%** (F1: 26.85%) | ชนะ Majority เล็กน้อยใน Fold 2-3 แต่แพ้ใน Fold 1 (57.6% vs 65.0%) หักต้นทุนแล้วขาดทุนเฉลี่ย -0.8% ถึง -1.0% |
| **Task 3: คู่/คี่ T+1 (Even/Odd)** | **ADVANC** | Majority Baseline: 54.3% | 🏆 **ANN / LogReg / SVM** | **Acc: 52.32 ± 1.84%** (F1: 60.03%) | Pooled Acc = 52.08% ใกล้เคียง Random 50/50 พอดี ยืนยันสถานะ Pure Noise |
| **Task 3: คู่/คี่ T+1 (Even/Odd)** | **KBANK** | Majority Baseline: 41.8% | 🏆 **CatBoost / ANN** | **Acc: 50.40 ± 5.54%** (F1: 55.93%) | Pooled Acc = 50.08% แทบเท่ากับ Random 50/50 พอดี ยืนยันสถานะ Pure Noise |

4. **ภาพรายงานการวินิจฉัย Feature Noise & Redundancy (Visual Diagnostic Reports):**
   * **Task 1 (Price Regression):** [ADVANC Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/ADVANC_feature_noise_audit.png) | [KBANK Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task1_price/plots/KBANK_feature_noise_audit.png)
   * **Task 2 (Direction Classification):** [ADVANC Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/ADVANC_feature_noise_audit.png) | [KBANK Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task2_direction/plots/KBANK_feature_noise_audit.png)
   * **Task 3 (Even/Odd Parity Classification):** [ADVANC Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/ADVANC_feature_noise_audit.png) | [KBANK Feature Noise Audit](file:///Users/timemy/Desktop/CN340/Stock%20trading/task3_evenodd/plots/KBANK_feature_noise_audit.png)

#### 10.2 การพิสูจน์ Zero Data Leakage และการวิเคราะห์ Overfitting ตามความเป็นจริง
* **Zero Feature Leakage (Technical Verification):** การคำนวณ Technical Indicators ทั้งหมดเป็น Pure Causal เราพิสูจน์โดยการทดสอบตัดข้อมูลที่ 400, 700, 1,000 และ 1,250 แถว แล้วเปรียบเทียบค่าฟีเจอร์กับชุดข้อมูลเต็ม พบว่าค่าตรงกัน 100% ไม่มี Lookahead รั่วไหล, `StandardScaler` ฟิตเฉพาะบน Train Window และมี Embargo 5 วัน
* **Overfitting & Market Efficiency Reality:** โมเดลกลุ่ม Tree Ensembles มี High Model Capacity จึงจดจำรูปแบบ In-sample ได้ดี (Train Acc ~70–80%) แต่เมื่อทดสอบบนข้อมูลปี 2026 ซึ่งเป็นช่วงเวลาที่โมเดล Fold 3 ไม่เคยเห็น ผลการทำนายลดลงมาอยู่ที่ระดับ 50.0% – 55.5% ใกล้เคียงกับ Majority Baseline และ Random Walk ซึ่งสะท้อนว่าตลาดหุ้นไทยในขอบฟ้าเวลา Next-Day ($T+1$) มีประสิทธิภาพสูง (EMH) และสัญญาณในอดีตไม่ได้สร้างความได้เปรียบทางสถิติอย่างยั่งยืน
* **Advanced Metrics Confirmation:** ในการวัดผลแบบปราศจากภาพลวงตาของ Class Imbalance พบว่า Balanced Accuracy = 50.0% – 51.5%, AUC = 0.48 – 0.52, MCC = 0.01 – 0.03 และ Brier Score ใกล้เคียง Base Rate ข้อมูลเชิงประจักษ์เหล่านี้ยืนยันว่าการตั้งค่า Dynamic Hurdle Gate $\ge 0.80\%$ ในระบบ Paper Trading เพื่อ Hold เงินสด 100% คือการบริหารความเสี่ยงระดับสถาบันที่ช่วยรักษาเงินทุน 1,000,000 บาทได้ดีที่สุด

---

### 11. มาตรการ Zero Data Leakage บริสุทธิ์ 100% & การวิเคราะห์เชิงปริมาณล่าสุด

1. **การขจัด `.bfill()` สู่ Pure Chronological Dropna:**
   * ลบการใช้ `.bfill()` ใน 20 วันแรกของชุดทดสอบออกทั้งหมด โดยใช้ pure `df.dropna().reset_index(drop=True)` สอดคล้องกับข้อกำหนดในหมวดที่ 2 บรรทัดที่ 25 อย่างเคร่งครัด
   * ป้องกันปัญหา Look-ahead Bias จากการย้อนเติมค่าในอดีต ทำให้โมเดลประเมินบนข้อมูลที่เป็นธรรมชาติและโปร่งใสที่สุด
2. **การซิงโครไนซ์ Tick Size ในขั้นตอน SFS & SBE:**
   * ปรับพารามิเตอร์จำลองราคาให้ตรงตามกฎตลาดหลักทรัพย์ (SET): **ADVANC = 0.50 บาท** และ **KBANK = 1.00 บาท**
   * กราฟ Features Efficiency Curves มีแกน X และลำดับการคัดเลือกสอดคล้องกับชุดฟีเจอร์ไฟนอล 100%
3. **การวิเคราะห์การกระจายความสำคัญของ Volatility Estimators:**
   * ฟีเจอร์ประเภท Undirected ($\ge 0$) เช่น `Garman_Klass_Vol` ลดทอนคะแนน Importance ลงเนื่องจากความซ้ำซ้อนกับ `Parkinson_Vol` ($r=0.965$) และการที่โมเดลเทน้ำหนักไปที่ฟีเจอร์ Directional Momentum (`Overnight_Gap`, `Intraday_Return`, `Upper_Shadow`) และ Absolute Price Level Buffer (`ATR_14`) แทน เพื่อให้ตอบโจทย์การทำนายทิศทางและราคาปิดแท้จริงได้อย่างแม่นยำสูงสุด
4. **การคำนวณ MAE แท้จริง (True Out-of-Sample MAE) แทนการประมาณค่า:**
   * แก้ไขโค้ดใน `task1_price/run.py` ให้บันทึกและคำนวณค่า MAE จริงจาก Out-of-Sample Predictions ในทุก Fold ของ Walk-Forward Validation และแสดงผลบนกราฟ `plots/*_model_comparison.png` ยกเลิกสูตรประมาณการเดิม ($RMSE \times 0.72$) เพื่อความเที่ยงตรงทางสถิติสูงสุด
5. **การวิเคราะห์อิทธิพลของ Overnight Open Gap (Causal Audit & Academic Honesty):**
   * ตรวจสอบพบว่าความแม่นยำ 62–70% ใน Same-Day โมเดล (Task 1 & 2) มีสาเหตุหลักมาจากฟีเจอร์ `Overnight_Gap` ($(Open_t - Close_{t-1}) / Close_{t-1}$)
   * การตรวจสอบเชิงประจักษ์ยืนยันว่า **เพียงแค่ดูเครื่องหมายของ Gap เช้า ($Open_t > Close_{t-1}$) ก็สามารถทายทิศทาง Close วันนั้นได้แม่นยำถึง 66.01% (ADVANC) และ 68.49% (KBANK)** โดยไม่ต้องใช้โมเดล ML ใดๆ
   * สัญญาณดังกล่าวไม่สามารถนำไปเทรด Close-to-Close จริงได้ เพราะ ณ เวลาที่ทราบราคาเปิด Gap ได้เกิดขึ้นไปแล้ว การคิดผลตอบแทนจาก Close เมื่อวานจึงเป็นการคิดผลตอบแทนก่อนเวลาเทรดจริง ดังนั้นในการเทรดจริงจึงต้องใช้โมเดล Next-Day เท่านั้น
6. **การประเมินโมเดล Next-Day ($T+1$) ตามทฤษฎี Efficient Market Hypothesis (EMH):**
   * เมื่อตัด Lookahead และ Open Gap ออก แล้วพยากรณ์ข้าม 1 วันทำการ ($Close_t \to Close_{t+1}$) โมเดลแทบไม่มี Statistical Edge เหนือตลาด:
     * **ADVANC:** เกิดปรากฏการณ์ Class Collapse (ทำนายว่า Up เพียง 8–10% ของวัน) ใน Fold 3 ได้ความแม่นยำ 50.0% ซึ่งต่ำกว่า Majority Baseline (54.3%)
     * **KBANK:** ดีกว่า Majority เพียงเล็กน้อยใน Fold 2–3 แต่แพ้ใน Fold 1 (57.6% vs 65.0%)
     * **ผลกระทบของ Transaction Costs:** หากเปิดเทรดทุกวันโดยไม่มีตัวกรอง เมื่อหักค่าคอมมิชชั่นไป-กลับ ($0.336\%$) และ Slippage 1–2 Ticks (~0.28% - 0.40%) จะมีผลขาดทุนสุทธิเฉลี่ย **-0.8% ถึง -1.0% ต่อเทรด**
     * การตั้งค่า Hurdle Rate ขั้นต่ำให้สูงกว่าต้นทุนความเสียดทานจริง ($\ge 0.80\%$) จึงเป็นเงื่อนไขบังคับเพื่อความปลอดภัยของเงินทุน
7. **สถาปัตยกรรมระบบ Paper Trading ที่สอดคล้องกับกลไกตลาดจริง ([paper_trading/](paper_trading/)):**
   * ปรับปรุง `paper_trading/paper_trader.py` ให้ใช้สัญญาณจากโมเดล Next-Day ($T+1$) เท่านั้น โดยแสดง Same-Day เป็นเพียงข้อมูลเปรียบเทียบในอดีต (Retrospective Diagnostics)
   * ซิงโครไนซ์วันส่งคำสั่งและวันประเมินผล: ส่งคำสั่ง ณ ราคาปิดวันนี้ ($Close_t$) และชำระราคาที่ราคาปิดวันทำการถัดไป ($Close_{t+1}$)
   * **Fail-fast ในโหมด Live:** หาก Yahoo Finance ส่งข้อมูลไม่ครบหรือเชื่อมต่อไม่ได้ ระบบจะแจ้งเตือนและปฏิเสธการทำงาน (Raise Error) ทันที โดยไม่ fallback ไปใช้ข้อมูลเก่าของ 28 ส.ค. แบบเงียบๆ เพื่อป้องกันการบันทึกประวัติเพี้ยน
   * **Idempotency Guard:** ตรวจสอบประวัติใน Ledger หากวันทำการนั้นถูกบันทึกไปแล้ว จะไม่เขียนแถวซ้ำซ้อน
   * **Capital Preservation Strategy:** กำหนด Hurdle Rate ขั้นต่ำ $\ge 0.80\%$ สูงกว่าต้นทุนความเสียดทานไป-กลับจริง (~0.62% ADVANC / ~0.74% KBANK) ในวันที่ผลตอบแทนคาดหวังต่ำ ระบบจะเลือก **HOLD (ถือเงินสด 100%)** เพื่อรักษาเงินต้น 1,000,000 บาท ไม่ให้ถูก Transaction Drag กัดกิน
   * รองรับโหมด Long-Only เป็นค่าเริ่มต้น (สะท้อนข้อจำกัดของบัญชีเงินสด SET ที่ห้าม Naked Shorting)
   * เพิ่มการตรวจสอบสถานะเวลาทำการตลาดหุ้นไทย (แจ้งเตือนอย่างเด่นชัดหากสั่งรันระหว่างเวลา 10:00–16:40 น. ว่าแท่งราคายังไม่เสร็จสิ้น)
   * เพิ่มคำสั่ง `--reset` เพื่อล้างสมุดบัญชีจำลอง พร้อมสำหรับการแข่งขันจริง 1 เดือน (28 ก.ย. – 28 ต.ค.)



