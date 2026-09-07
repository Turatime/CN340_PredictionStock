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

### 7. การแบ่ง Test Case / Validation (Evaluation Split)

ตามหลักการของ Time-Series Machine Learning **ห้ามทำการสุ่มแถว (Random Shuffle K-Fold)** โดยเด็ดขาด เพราะจะเกิด Data Leakage เราจึงใช้เทคนิค **Walk-Forward Chronological Split** แบ่งข้อมูลตามแกนเวลา 3 ช่วงดังนี้:

1. **Train Set (2021-01-01 ถึง 2024-12-31):** 4 ปีเต็ม (~960 วันทำการ)  
   $\rightarrow$ ให้โมเดลเรียนรู้โครงสร้างตลาด แนวโน้มเศรษฐกิจมหภาค และความผันผวนในระยะยาว
2. **Validation Set (2025-01-01 ถึง 2025-10-31):** 10 เดือน (~200 วันทำการ)  
   $\rightarrow$ ใช้สำหรับคัดเลือก Features (Forward Selection / Plateau Analysis), จูน Hyperparameters, และตรวจจับอาการ Overfitting
3. **Test Set (2025-11-01 ถึง 2026-08-31):** 10 เดือน (~185 วันทำการ)  
   $\rightarrow$ ข้อสอบชุดสุดท้ายที่จำลองโลกความเป็นจริง (Out-of-Sample Final Evaluation) โมเดลจะไม่เคยเห็นข้อมูลนี้มาก่อนจนกว่าจะวัดผลรอบสุดท้าย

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
   * `task2_direction/plots/KBANK_confusion_matrix_winrate.png`
   * `task3_evenodd/plots/KBANK_confusion_matrix_winrate.png`
4. **Actual vs Predicted Price with Error Ribbon:**
   * `task1_price/plots/KBANK_actual_vs_pred_price.png`
   * `task1_price/plots/ADVANC_actual_vs_pred_price.png`
