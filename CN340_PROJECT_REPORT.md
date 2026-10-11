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

#### 5.3 ผลการทดลองจริง: Backward Elimination บน Train Window (Fold 1)
การคัดเลือกจริงทำด้วยสคริปต์เดียวครอบคลุมทั้ง 6 Tasks: [`feature_selection/select_features.py`](feature_selection/select_features.py) (รายละเอียดเต็มใน [`FEATURE_SELECTION_REPORT.md`](FEATURE_SELECTION_REPORT.md))

* **Phase A:** ตัดฟีเจอร์ที่ซ้ำซ้อนกัน ($|r| \ge 0.88$) คำนวณบน Train ของ Fold 1 (2021–2023) เท่านั้น
* **Phase B:** Backward Elimination ตัดทีละตัวจนเหลือ 1 ตัว วัดผลบน 3 Inner Expanding Splits (Embargo 5 วัน) ด้วย Proxy Model (Ridge / Logistic Regression) แล้ว **เลือกจุดที่ Validation Loss เฉลี่ยต่ำที่สุด** (ไม่มีการล็อกจำนวนขั้นต่ำ)

ตัวอย่าง Task 2 Next-Day ADVANC (Log-Loss บน Inner Validation):

```
k=25 (หลัง Phase A) --> Log-Loss = 0.6958
k=20                --> Log-Loss = 0.6795
k=15                --> Log-Loss = 0.6679
k=12                --> Log-Loss = 0.6674 🌟 [จุดต่ำสุด: เลือกชุดนี้]
k=8                 --> Log-Loss = 0.6682
k=4                 --> Log-Loss = 0.6708
k=1                 --> Log-Loss แย่ลงต่อเนื่อง
```

> **ข้อสรุป:** จำนวนฟีเจอร์ที่ดีที่สุดแตกต่างกันตาม Task และหุ้น (2–12 ตัว จากเดิม 13–32 ตัว) การใส่ฟีเจอร์ครบทุกตัวให้ Validation Loss แย่กว่าชุดที่คัดแล้วในทุก Task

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

#### 6.1 Hyperparameter Tuning & การลด Overfitting ([`model_tuning.py`](model_tuning.py))
* ทุกโมเดลถูกจูนบน **Inner Validation** ภายใน Train Window ของแต่ละ Fold (ไม่แตะ Test) ด้วยเกณฑ์เดียวกับที่ใช้เลือกโมเดลผู้ชนะ แล้วจึง Retrain บน Train Window เต็ม
* Search Space ของโมเดล Tree มีเฉพาะค่าที่จำกัดความซับซ้อน: RandomForest ลึก 3–5 และ ≥ 20 ตัวอย่างต่อ Leaf, CatBoost/XGBoost ลึก 2–3 พร้อม L2 Regularization; โมเดลอื่นจูนค่า Regularization (Logistic C, Ridge alpha, SVM C, ANN alpha)
* ผล: ช่องว่าง Train–Test ของ Next-Day Direction ลดจาก 17–29 จุด เหลือ 7.5–11.0 จุด และ Same-Day Direction ดีขึ้น (ADVANC 68.2%, KBANK 71.1%)

### 7. การแบ่ง Test Case / Validation (Evaluation Split & 3-Fold Walk-Forward)

ตามหลักการของ Time-Series Financial Machine Learning **ห้ามทำการสุ่มแถว (Random Shuffle K-Fold)** โดยเด็ดขาด เพราะจะเกิด Data Leakage และ Look-ahead Bias ระบบจึงใช้มาตรฐาน **3-Fold Rolling Window Walk-Forward Validation (WFV)** จำลองการเทรดจริงต่อเนื่อง 3 ปีเต็ม:

```
[ข้อมูลเต็ม 2021-2026: ~1,375 วันทำการ]
  ├─ Fold 1: Train 2021-2023 (~705 วัน) ──► Test Out-of-Sample: 2024 (243 วัน) [Post-COVID & Inflation]
  ├─ Fold 2: Train 2022-2024 (~727 วัน) ──► Test Out-of-Sample: 2025 (242 วัน) [Transition & Steady Expansion]
  └─ Fold 3: Train 2023-2025 (~728 วัน) ──► Test Out-of-Sample: 2026 (164-165 วัน) [High Interest & Late Bull]
  ───────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลา Out-of-Sample จริงต่อเนื่อง: 642 - 643 วันเทรด (2024 - 2026) ไร้รอยต่อ
```

#### กลไกป้องกัน Data Leakage และ Look-ahead Bias 3 ชั้น:
1. **Inner Validation Model Selection:** ในแต่ละ Fold แบ่ง Train (~725 วัน) เป็น Inner Train (80%) และ Inner Val (20%) เพื่อคัดเลือก Best Model จากนั้น Retrain บน Full Train และทดสอบ Test Set เพียง **ครั้งเดียว**
2. **Causal Indicator Pre-computation:** คำนวณ Features ย้อนหลังบน Full Series ก่อนแบ่งช่วงเวลา จึงไม่มีข้อมูลในอนาคตหลุดข้าม และไม่สูญเสียแถวต้นปีใน Test Set
3. **Scaling Boundary:** ฟิต `StandardScaler` บน Train Window เท่านั้น แล้วนำไป Transform บน Test Set

---

### 8. แผนผังและ Visualizations ที่พร้อมใช้แสดงผล

รูปภาพผลการทดลองทั้งหมดถูกบันทึกไว้ในโฟลเดอร์ `plots/` ของแต่ละ Task:

1. **Feature Selection Results & RFE Efficiency Curves:**
   * ผลการคัดเลือก (Trajectory ทีละขั้น + ตารางก่อน/หลัง): `feature_selection/results/`
   * `task*/plots/{ADVANC,KBANK}_rfe_importance_efficiency.png` (ลำดับความสำคัญของฟีเจอร์ชุดสุดท้ายในแต่ละ Task)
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
  * ต้นทุนความเสียดทานจริง (Transaction Friction) ไป-กลับ อยู่ที่ **~0.68% (ADVANC)** และ **~0.70% (KBANK)** เฉลี่ยช่วงทดสอบ (ค่าคอมมิชชั่น $0.336\%$ รวมภาษี + Slippage 1 Tick ตามตาราง SET)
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

เพื่อลด Overfitting โดยไม่แตะข้อมูล Test (2024–2026) การตัดฟีเจอร์ทั้งหมดทำบน Train Window ของ Fold 1 ผ่าน [`feature_selection/select_features.py`](feature_selection/select_features.py):

#### 10.1 ผลการวินิจฉัย Noise และการตัดฟีเจอร์ซ้ำซ้อน
1. **Multicollinearity Removal ($|r| \ge 0.88$):**
   * ตัด `Intraday_Return` (ซ้ำกับ `Overnight_Gap`/`Adj_Overnight_Gap`), `Dist_EMA5/10/20` (ซ้ำกับ `Price_vs_SMA5/20`), `Parkinson_Vol` (ซ้ำกับ `Garman_Klass_Vol`), `Tick_Spread` (ซ้ำกับ `Price_Fractional`), `VWAP_Slope` (ซ้ำกับ `ROC_1D`)
2. **Backward Elimination (Min Validation Loss):**
   * ตัดทีละตัวบน 3 Inner Walk-Forward Splits และเลือกจุดที่ Loss เฉลี่ยต่ำที่สุด ได้ 2–12 ฟีเจอร์ต่อ Task (ตารางเต็มใน `feature_selection/results/summary.md`)
3. **ตารางสรุปผลการทดสอบอย่างเป็นทางการ: 3-Fold Walk-Forward Validation (642 – 643 วันเทรด Out-of-Sample):**

##### 🔹 กลุ่มที่ 1: Same-Day Tasks (Benchmark: ราคาปิดเมื่อวาน + ราคาเปิดเช้าวันนี้ ทำนายราคาปิด 16:30 น.)
> 💡 **หมายเหตุทางเทคนิคและสุขอนามัยข้อมูล (Data Hygiene Note):**  
> * ตัวแปร `Price_1600` ในโค้ดนิยามจากราคาปิดวันก่อนหน้า (`Close.shift(1)`) ร่วมกับราคาเปิดเช้าวันนี้ (`Open`) เพื่อเป็นเกณฑ์ Benchmark เชิงทดลอง มิใช่ Intraday Feed สด  
> * ความแม่นยำ ~62–70% ใน Same-Day ได้รับอิทธิพลจาก Overnight Gap ซึ่งสะท้อนการแกว่งตัวระหว่างวัน แต่ไม่สามารถนำมาตั้งคำสั่งซื้อขายจริงที่ราคาปิดได้ (Strategy Leakage)  
> * **Task 3 (Even/Odd):** ข้อมูลในอดีตเป็น Dividend-Adjusted Price ทำให้ทศนิยมไม่ใช่ราคา Tick บนกระดาน SET แบบดิบ ผลการทดสอบจึงเป็นหลักฐานเชิงประจักษ์ (Academic Null Hypothesis Test) ว่าราคาปิดระดับเศษสตางค์เป็น Pure Microstructure Noise และไม่ได้ถูกนำมาใช้เปิดสถานะในระบบเทรดจริง

| โจทย์ (Task) | หุ้น | Baseline เปรียบเทียบ | โมเดลชนะเลิศ (Adaptive WFV) | ผลการทดสอบเฉลี่ย (Mean ± Std) | ไฮไลท์เชิงปริมาณ & ข้อค้นพบทางสถิติ |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Task 1: ราคาปิด (Price Regression)** | **ADVANC** | Naive RMSE: 3.753 บ. | 🏆 **Ridge / Ridge / Ridge** | **RMSE: 3.43 ± 0.82 บ.** (MAE: 2.456 บ.) | 🟢 **Direction Acc (pooled) = 57.23%** RMSE ดีกว่า Naive เฉลี่ย +0.32 บ. · ได้อิทธิพลจาก Overnight Open Gap (ใช้ราคาเปิดวันเดียวกัน) |
| **Task 1: ราคาปิด (Price Regression)** | **KBANK** | Naive RMSE: 1.990 บ. | 🏆 **Ridge / Ridge / CatBoost** | **RMSE: 1.75 ± 0.67 บ.** (MAE: 1.221 บ.) | 🟢 **Direction Acc (pooled) = 67.19%** RMSE ดีกว่า Naive เฉลี่ย +0.24 บ. · ได้อิทธิพลจาก Overnight Open Gap (ใช้ราคาเปิดวันเดียวกัน) |
| **Task 2: ทิศทางราคา (Direction)** | **ADVANC** | Random 50% / Naive Majority 53.9% | 🏆 **XGBoost / CatBoost / RandomForest** | **Acc: 63.87 ± 2.87%** (F1: 55.58%) | 🟢 **Pooled Acc = 63.45%** ได้อิทธิพลจาก Overnight Open Gap |
| **Task 2: ทิศทางราคา (Direction)** | **KBANK** | Random 50% / Naive Majority 52.6% | 🏆 **Stacking / LogReg / RandomForest** | **Acc: 65.44 ± 2.35%** (F1: 57.95%) | 🟢 **Pooled Acc = 65.47%** ได้อิทธิพลจาก Overnight Open Gap |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **ADVANC** | Random 50% / Naive Majority 54.4% | 🏆 **XGBoost / CatBoost / SVM** | **Acc: 52.26 ± 4.28%** (F1: 62.28%) | 🟡 **Pooled Acc = 52.72%** ใกล้เคียง Random 50/50 คำนวณบน Adjusted Price จึงไม่มีความหมายเชิงตลาดจริง |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **KBANK** | Random 50% / Naive Majority 49.6% | 🏆 **SVM / ANN / ANN** | **Acc: 47.66 ± 2.13%** (F1: 51.58%) | 🟡 **Pooled Acc = 47.43%** ใกล้เคียง Random 50/50 คำนวณบน Adjusted Price จึงไม่มีความหมายเชิงตลาดจริง |

##### 🔹 กลุ่มที่ 2: Next-Day Tasks (ระบบเทรดจริง: พยากรณ์ล่วงหน้า 1 วันทำการเต็ม $T+1$ อิง Daily Bar สิ้นวัน $t$)
> 🛡️ **การประเมินผลเชิงปริมาณขั้นสูง (Advanced Econometric & Risk Evaluation):**  
> * **Balanced Accuracy & AUC:** โมเดลทิศทาง Next-Day มี Balanced Accuracy (Pooled) อยู่ที่ 50.3% – 50.4% และ ROC-AUC อยู่ที่ 0.51 – 0.54 ยืนยันว่าไม่มีความได้เปรียบเหนือบังเอิญอย่างมีนัยสำคัญ ($p > 0.05$ เทียบกับ Majority Baseline ทุก Fold)  
> * **Out-of-Sample Return $R^2$:** อยู่ในช่วง $-0.059$ ถึง $+0.017$ (ราย Fold; Pooled: ADVANC $-0.008$ / KBANK $-0.015$) สะท้อนทฤษฎี Efficient Market Hypothesis (Weak-form EMH)  
> * **Friction Hurdle Gate ($\ge 0.80\%$):** หากเปิดออเดอร์ Long ทุกวันที่โมเดลทาย Up จะขาดทุนจากค่าคอมฯ และ Slippage เฉลี่ย -0.4% ถึง -0.6% ต่อเทรด ระบบจึงกำหนด Hurdle เพื่อ **HOLD เงินสด 100% (Capital Preservation)** รักษาระดับ Max Drawdown = 0.00% ปกป้องเงินทุน 100,000 บาท

| โจทย์ (Task) | หุ้น | Baseline เปรียบเทียบ | โมเดลชนะเลิศ (Adaptive WFV) | ผลการทดสอบเฉลี่ย (Mean ± Std) | ไฮไลท์เชิงปริมาณ & ข้อค้นพบทางสถิติ |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Task 1: ราคาปิด T+1 (Price)** | **ADVANC** | Naive RMSE: 3.756 บ. | 🏆 **RandomForest / Ridge / RandomForest** | **RMSE: 3.78 ± 1.03 บ.** (MAE: 2.668 บ.) | 🟡 Pooled RMSE 3.712 vs Naive 3.687 (-0.025 บ.) · Dir Acc 49.7% — ใกล้เคียง Random Walk บนขอบฟ้า T+1 |
| **Task 1: ราคาปิด T+1 (Price)** | **KBANK** | Naive RMSE: 1.993 บ. | 🏆 **CatBoost / Ridge / Ridge** | **RMSE: 1.99 ± 0.69 บ.** (MAE: 1.368 บ.) | 🟡 Pooled RMSE 1.966 vs Naive 1.967 (+0.001 บ.) · Dir Acc 49.8% — ใกล้เคียง Random Walk บนขอบฟ้า T+1 |
| **Task 2: ทิศทาง T+1 (Direction)** | **ADVANC** | Random 50% / Naive Majority 54.0% | 🏆 **LogReg / SVM / CatBoost** | **Acc: 52.12 ± 5.91%** (F1: 27.05%) | 🔴 ทาย Up 19% ของวัน · Acc vs Majority ราย fold: 57.6% vs 54.3% / 52.9% vs 55.4% / 45.9% vs 52.2% · Balanced Acc 50.3%, AUC 0.51 |
| **Task 2: ทิศทาง T+1 (Direction)** | **KBANK** | Random 50% / Naive Majority 52.5% | 🏆 **CatBoost / SVM / SVM** | **Acc: 51.60 ± 2.77%** (F1: 27.01%) | 🔴 ทาย Up 18% ของวัน · Acc vs Majority ราย fold: 53.1% vs 51.4% / 53.3% vs 54.5% / 48.4% vs 51.6% · Balanced Acc 50.4%, AUC 0.54 |
| **Task 3: คู่/คี่ T+1 (Even/Odd)** | **ADVANC** | Random 50% / Naive Majority 54.5% | 🏆 **CatBoost / SVM / RandomForest** | **Acc: 55.45 ± 1.56%** (F1: 66.82%) | 🟡 Pooled Acc 55.45% ใกล้เคียง Random 50/50 — Microstructure Noise |
| **Task 3: คู่/คี่ T+1 (Even/Odd)** | **KBANK** | Random 50% / Naive Majority 49.5% | 🏆 **CatBoost / RandomForest / RandomForest** | **Acc: 48.22 ± 4.98%** (F1: 47.10%) | 🟡 Pooled Acc 47.51% ใกล้เคียง Random 50/50 — Microstructure Noise |

4. **ภาพรายงานการคัดเลือกฟีเจอร์:** `feature_selection/results/trajectory_<task>_<ticker>.csv` และ `task*/plots/*_rfe_importance_efficiency.png`

#### 10.2 การพิสูจน์ Zero Data Leakage และการวิเคราะห์ Overfitting ตามความเป็นจริง
* **Zero Feature Leakage (Technical Verification):** การคำนวณ Technical Indicators ทั้งหมดเป็น Pure Causal เราพิสูจน์โดยการทดสอบตัดข้อมูลที่ 400, 700, 1,000 และ 1,250 แถว แล้วเปรียบเทียบค่าฟีเจอร์กับชุดข้อมูลเต็ม พบว่าค่าตรงกัน 100% ไม่มี Lookahead รั่วไหล, `StandardScaler` ฟิตเฉพาะบน Train Window และมี Embargo 5 วัน
* **Same-Row Leakage Test (Same-Day):** ทดสอบเปลี่ยนค่า Close/High/Low/Volume ของวันที่ต้องทำนาย พบว่าฟีเจอร์ของวันนั้นไม่เปลี่ยน (ใช้แค่ราคา Open ของวันนั้น ซึ่งเป็น Strategy Leakage ที่ระบุไว้แล้ว)
* **Overfitting (Train vs Test ของโมเดล Fold 3 ที่ใช้จริง):** ก่อนจูน โมเดล Tree มีช่องว่างใหญ่ (Next-Day Direction KBANK CatBoost 81.7% → 53.0%) หลังจำกัดความซับซ้อนของ Tree และจูน Hyperparameter บน Inner Validation ([`model_tuning.py`](model_tuning.py)) ช่องว่างสูงสุดลดจาก 28.7 เหลือ 16.4 จุด และ Next-Day Direction เหลือ 7.5–11.0 จุด (เช่น KBANK LogReg 59.9% → 52.4%, ADVANC CatBoost depth 3 65.3% → 54.3%; ตัวเลขชุดนี้วัดก่อนซ่อมแท่งค้างในข้อมูลปี 2024)
* **Advanced Metrics Confirmation:** ในการวัดผลแบบปราศจากภาพลวงตาของ Class Imbalance พบว่า Balanced Accuracy (Pooled) = 50.3% – 50.4%, AUC = 0.51 – 0.54, MCC = 0.008 – 0.009, Brier Score ราย Fold = 0.247 – 0.266 (แย่กว่าหรือเท่ากับ Constant Base Rate ที่ 0.247 – 0.250 ในทุก Fold) และ Task 3 เนื่องจากคำนวณจากราคา Adjusted จึงไม่มีความหมายเชิงตลาดจริง ข้อมูลเชิงประจักษ์เหล่านี้ยืนยันว่าการตั้งค่า Dynamic Hurdle Gate $\ge 0.80\%$ ในระบบ Paper Trading เพื่อ Hold เงินสด 100% คือการบริหารความเสี่ยงที่ช่วยรักษาเงินทุน 100,000 บาทได้ดีที่สุด

---

### 11. มาตรการ Zero Data Leakage บริสุทธิ์ 100% & การวิเคราะห์เชิงปริมาณล่าสุด

1. **การขจัด `.bfill()` สู่ Pure Chronological Dropna:**
   * ลบการใช้ `.bfill()` ใน 20 วันแรกของชุดทดสอบออกทั้งหมด โดยใช้ pure `df.dropna().reset_index(drop=True)` สอดคล้องกับข้อกำหนดในหมวดที่ 2 บรรทัดที่ 25 อย่างเคร่งครัด
   * ป้องกันปัญหา Look-ahead Bias จากการย้อนเติมค่าในอดีต ทำให้โมเดลประเมินบนข้อมูลที่เป็นธรรมชาติและโปร่งใสที่สุด
2. **การซิงโครไนซ์ Tick Size ในขั้นตอน SFS & SBE:**
   * ปรับพารามิเตอร์จำลองราคาให้ตรงตามกฎตลาดหลักทรัพย์ (SET): **ADVANC = 1.00 บาท** และ **KBANK = 0.50 บาท**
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
     * **ADVANC:** ทำนายว่า Up เพียง 12% ของวัน (4–24% ราย Fold) ผลจึงเกือบเท่าการทายเสียงข้างมาก (Fold 1: 62.6% vs 67.5%, Fold 2: 56.2% vs 55.8%, Fold 3: 54.3% vs 54.3%)
     * **KBANK:** ทำนายว่า Up เพียง 11% ของวัน เท่ากับ Majority ใน Fold 1 (65.0%) และ Fold 2 (55.0%) และแพ้ใน Fold 3 (52.4% vs 53.7%)
     * **ผลกระทบของ Transaction Costs:** หากเปิด Long ทุกวันที่โมเดลทาย Up โดยไม่มีตัวกรอง เมื่อหักค่าคอมมิชชั่นไป-กลับ ($0.336\%$) และ Slippage 1 Tick ตามตาราง SET (~0.25% - 0.50%) จะมีผลขาดทุนสุทธิเฉลี่ย **-0.4% ถึง -0.6% ต่อเทรด** (Backtest เป็น Long-Only ตามบัญชีเงินสด SET)
     * การตั้งค่า Hurdle Rate ขั้นต่ำให้สูงกว่าต้นทุนความเสียดทานจริง ($\ge 0.80\%$) จึงเป็นเงื่อนไขบังคับเพื่อความปลอดภัยของเงินทุน
7. **สถาปัตยกรรมระบบ Paper Trading ที่สอดคล้องกับกลไกตลาดจริง ([paper_trading/](paper_trading/)):**
   * ปรับปรุง `paper_trading/paper_trader.py` ให้ใช้สัญญาณจากโมเดล Next-Day ($T+1$) เท่านั้น โดยแสดง Same-Day เป็นเพียงข้อมูลเปรียบเทียบในอดีต (Retrospective Diagnostics)
   * ซิงโครไนซ์วันส่งคำสั่งและวันประเมินผล: ส่งคำสั่ง ณ ราคาปิดวันนี้ ($Close_t$) และชำระราคาที่ราคาปิดวันทำการถัดไป ($Close_{t+1}$)
   * **Fail-fast ในโหมด Live:** หาก Yahoo Finance ส่งข้อมูลไม่ครบหรือเชื่อมต่อไม่ได้ ระบบจะแจ้งเตือนและปฏิเสธการทำงาน (Raise Error) ทันที โดยไม่ fallback ไปใช้ข้อมูลเก่าของ 28 ส.ค. แบบเงียบๆ เพื่อป้องกันการบันทึกประวัติเพี้ยน
   * **Idempotency Guard:** ตรวจสอบประวัติใน Ledger หากวันทำการนั้นถูกบันทึกไปแล้ว จะไม่เขียนแถวซ้ำซ้อน
   * **Capital Preservation Strategy:** กำหนด Hurdle Rate ขั้นต่ำ $\ge 0.80\%$ สูงกว่าต้นทุนความเสียดทานไป-กลับจริง (เฉลี่ย ~0.68% ADVANC / ~0.70% KBANK) ในวันที่ผลตอบแทนคาดหวังต่ำ ระบบจะเลือก **HOLD (ถือเงินสด 100%)** เพื่อรักษาเงินต้น 100,000 บาท ไม่ให้ถูก Transaction Drag กัดกิน
   * รองรับโหมด Long-Only เป็นค่าเริ่มต้น (สะท้อนข้อจำกัดของบัญชีเงินสด SET ที่ห้าม Naked Shorting)
   * เพิ่มการตรวจสอบสถานะเวลาทำการตลาดหุ้นไทย (แจ้งเตือนอย่างเด่นชัดหากสั่งรันระหว่างเวลา 10:00–16:40 น. ว่าแท่งราคายังไม่เสร็จสิ้น)
   * เพิ่มคำสั่ง `--reset` เพื่อล้างสมุดบัญชีจำลอง พร้อมสำหรับการแข่งขันจริง 1 เดือน (28 ก.ย. – 28 ต.ค.)



