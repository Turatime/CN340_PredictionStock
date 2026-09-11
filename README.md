# 📈 โครงงานพัฒนาโมเดล Machine Learning ทำนายราคาหุ้น (ADVANC & KBANK)
> **วิชา CN340 Machine Learning Project**  
> มหาวิทยาลัยธรรมศาสตร์

ระบบปัญญาประดิษฐ์และ Machine Learning ขั้นสูงสำหรับการวิเคราะห์และทำนายพฤติกรรมราคาหุ้น **ADVANC** (กลุ่มสื่อสารโทรคมนาคม) และ **KBANK** (กลุ่มธนาคารพาณิชย์) ณ เวลา 16:00 น. ก่อนตลาดปิดทำการ โดยใช้ข้อมูลย้อนหลัง 5 ปี (ปี 2021 – 2026) อิงตามมาตรฐานสากล Financial Machine Learning และตรงตามเกณฑ์การประเมินวิชา CN340

---

## 🎯 1. ขอบเขตและโครงสร้าง 3 งานหลัก (Dedicated 3-Task Architecture)

ระบบถูกออกแบบให้แยกสถาปัตยกรรมออกเป็น **3 โฟลเดอร์งานอิสระ (3 Dedicated Tasks)** แต่ละงานมี Pipeline, ฟีเจอร์, โมเดล และการวิเคราะห์เฉพาะตัว:

```text
Stock trading/
├── task1_price/                       # 🏆 TASK 1: Price Prediction (Regression)
│   ├── run.py                         # ไปป์ไลน์หลัก Train -> Val -> Test
│   ├── run_feature_selection.py       # การวิเคราะห์ SFS & SBE (วัดด้วย RMSE เป็นบาท)
│   ├── audit_feature_noise.py         # วินิจฉัยสัญญาณรบกวน (Multicollinearity, MI & Drop-column)
│   ├── analyze_backtest_errors.py     # วินิจฉัยข้อผิดพลาดและกรอง Sideways Noise
│   ├── features/task_features.py      # ตัวแปรเฉพาะ Trend, Volatility, Lags, Microstructure
│   ├── models/model_factory.py        # ANN (MLP), CatBoost, RandomForest, Ridge, XGBoost
│   ├── visualization/visualize.py     # ตัวสร้างกราฟ Actual vs Pred, Error Ribbon, Benchmarks
│   ├── plots/                         # กราฟความละเอียดสูง 8 รูปภาพ (.png)
│   └── README.md                      # รายละเอียดโจทย์ ฟีเจอร์ และ Benchmark ประจำ Task 1
│
├── task2_direction/                   # 🏆 TASK 2: Direction Classification (Up/Down)
│   ├── run.py                         # ไปป์ไลน์หลัก Train -> Val -> Test
│   ├── run_feature_selection.py       # การวิเคราะห์ SFS & SBE (วัดด้วย Accuracy %)
│   ├── audit_feature_noise.py         # วินิจฉัยสัญญาณรบกวน (Multicollinearity, MI & Drop-column)
│   ├── analyze_backtest_errors.py     # วินิจฉัยข้อผิดพลาดและ Selective Trading
│   ├── features/task_features.py      # ตัวแปร Momentum, Price Action, RSI, MACD, Shadows
│   ├── models/model_factory.py        # ANN (MLP), CatBoost, RandomForest, LogisticRegression
│   ├── visualization/visualize.py     # ตัวสร้างกราฟ Confusion Matrix, Win Rate, Benchmarks
│   ├── plots/                         # กราฟความละเอียดสูง 8 รูปภาพ (.png)
│   └── README.md                      # รายละเอียดโจทย์ ฟีเจอร์ และ Benchmark ประจำ Task 2
│
├── task3_evenodd/                     # 🏆 TASK 3: Even/Odd Price Classification
│   ├── run.py                         # ไปป์ไลน์หลัก Train -> Val -> Test
│   ├── run_feature_selection.py       # การวิเคราะห์ SFS & SBE (Microstructure Noise Testing)
│   ├── audit_feature_noise.py         # วินิจฉัยสัญญาณรบกวน (Multicollinearity, MI & Drop-column)
│   ├── analyze_backtest_errors.py     # วินิจฉัยข้อผิดพลาดและ Selective Parity
│   ├── features/task_features.py      # ตัวแปร Microstructure, ATR, Spreads, Volume Ratio
│   ├── models/model_factory.py        # ANN (MLP), CatBoost, SVM, RandomForest, Logistic
│   ├── visualization/visualize.py     # ตัวสร้างกราฟ Parity Confusion Matrix, Benchmarks
│   ├── plots/                         # กราฟความละเอียดสูง 8 รูปภาพ (.png)
│   └── README.md                      # รายละเอียดโจทย์ ฟีเจอร์ และ Benchmark ประจำ Task 3
│
├── data/                              # ชุดข้อมูลย้อนหลัง 5 ปี (Train, Val, Test)
├── models/                            # เก็บไฟล์โมเดลที่บันทึกสำเร็จรูป (.pkl)
├── plots/                             # Master Plots รวบรวมภาพวิเคราะห์ทั้งหมด
├── run_feature_selection.py           # Master Runner รัน Feature Selection ครบทั้ง 3 Tasks
├── requirements.txt                   # รายการไลบรารีที่จำเป็น (รวม CatBoost, Scikit-learn ฯลฯ)
├── CN340_PROJECT_REPORT.md            # รายงานสรุปเชิงทฤษฎีและการประยุกต์ใช้ตามสไลด์บรรยาย
└── Update_SUMMARY.md                 # บันทึกประวัติการปรับปรุงระบบทั้งหมด (Updates 1 - 8)
```

---

## 🔬 2. หลักการและข้อกำหนดสำคัญตามวิชา CN340

1. **การแบ่งชุดข้อมูลตามลำดับเวลา (Walk-Forward Chronological Split):**
   * **Train Set (2021-01-01 ถึง 2024-12-31):** 4 ปีเต็ม (~968 วัน) เรียนรู้โครงสร้างเศรษฐกิจ
   * **Validation Set (2025-01-01 ถึง 2025-10-31):** 10 เดือน (~202 วัน) คัดเลือก Features และจูนพารามิเตอร์
   * **Test Set (2025-11-01 ถึง 2026-08-31):** 10 เดือน (178 วันใน Task 1 / 185 วันใน Task 2 & 3 หลังตัด Warm-up บริสุทธิ์ 100%) ข้อสอบ Out-of-Sample จริง
2. **Zero Data Leakage:**
   * สัญญาณทุกตัวคำนวณจากข้อมูล ณ เวลา $\le$ 16:00 น. หรือราคาปิดวันก่อนหน้า (`Close.shift(1)`)
   * ตัด `.bfill()` ออกจาก Pipeline ทุกตัวอย่างเด็ดขาด ใช้เฉพาะ pure `.dropna()` ป้องกัน Look-ahead Bias
   * `StandardScaler` ฟิตเฉพาะบนข้อมูลในอดีต (Train หรือ Train+Val) เท่านั้น ห้ามฟิตข้าม Test Set
3. **ข้อกำหนดโมเดล (3 Algorithms + Mandatory ANN):**
   * แต่ละงานต้องมี **3 Algorithms** โดยบังคับให้มี **Artificial Neural Network (ANN / MLP)** อย่างน้อย 1 ตัว
   * เปรียบเทียบครอบคลุม 3 ตระกูล: **Deep Learning (ANN)**, **Tree Ensemble (CatBoost / Random Forest)**, และ **Linear / Margin (Ridge / Logistic / SVM)**
4. **Feature Selection: Forward Selection (SFS) & Backward Elimination (SBE):**
   * แสดง **Features Efficiency Curve** พิสูจน์จุด Plateau Peak และป้องกันปัญหา Overfitting

---

## 📊 3. ตารางสรุปผลการทดสอบบนชุดข้อสอบจริง (Test Set Out-of-Sample Evaluation)

| โจทย์ (Task) | หุ้น | Baseline เปรียบเทียบ | โมเดลชนะเลิศ (Winner) | ผลงานบน Test Set | การเอาชนะ Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Task 1: ทำนายราคาปิดจริง (Exact Price)** | **KBANK** | Naive RMSE: 2.59 บ. | 🏆 **RandomForest (Tuned)** | **RMSE: 2.33 บ. (MAE: 1.59 บ.)** | 🟢 **Error เพียง 0.79% (Direction: 67.39%, Win Rate: 81.58%)** |
| **Task 1: ทำนายราคาปิดจริง (Exact Price)** | **ADVANC** | Naive RMSE: 4.53 บ. | 🏆 **RandomForest (Depth 5)** | **RMSE: 3.96 บ. (MAE: 2.94 บ.)** | 🟢 **Error เพียง 0.85% (Selective Win Rate: 80.56%)** |
| **Task 2: ทิศทางราคา (Direction Up/Down)** | **KBANK** | Random 50% / Majority 54.05% | 🏆 **RandomForest (Tuned)** | **Acc: 70.27% (F1: 60.99%)** | 🟢 **ชนะ Majority +16.22% (Precision: 76.79%)** |
| **Task 2: ทิศทางราคา (Direction Up/Down)** | **ADVANC** | Random 50% / Majority 55.68% | 🏆 **RandomForest (Tuned)** | **Acc: 68.65% (F1: 60.27%)** | 🟢 **ชนะ Majority +12.97% (Precision: 68.75%)** |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **KBANK** | Random 50.00% / Majority 55.68% | 🏆 **LogisticRegression** | **Acc: 56.76% (F1: 70.37%)** | 🟢 **ชนะ Random 50/50 Baseline +6.76%** |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **ADVANC** | Random 50.00% / Majority 55.68% | 🏆 **SVM (Tuned C=1.5)** | **Acc: 61.08% (F1: 72.31%)** | 🟢 **ชนะ Random 50/50 Baseline +11.08%** |

---

## 🛠️ 4. วิธีติดตั้งและสั่งรันระบบ (Quick Start Guide)

### ขั้นตอนที่ 1: ติดตั้งไลบรารี
```bash
python3 -m venv .venv
source .venv/bin/activate       # สำหรับ macOS / Linux
# .venv\Scripts\Activate.ps1   # สำหรับ Windows

pip install -r requirements.txt
```

### ขั้นตอนที่ 2: สั่งรัน Pipeline ของแต่ละงาน (อิสระ)
```bash
# 🔹 รัน Task 1: Price Regression
cd task1_price
python run.py
python run_feature_selection.py
python audit_feature_noise.py        # 🔍 วินิจฉัยสัญญาณรบกวน (Multicollinearity & Drop-column)
python analyze_backtest_errors.py    # 🔍 Diagnostic Error & Return Hurdle Filtering
cd ..

# 🔹 รัน Task 2: Direction Classification
cd task2_direction
python run.py
python run_feature_selection.py
python audit_feature_noise.py        # 🔍 วินิจฉัยสัญญาณรบกวน (Multicollinearity & Drop-column)
python analyze_backtest_errors.py    # 💎 Selective Trading (Confidence Filtering)
cd ..

# 🔹 รัน Task 3: Even/Odd Classification
cd task3_evenodd
python run.py
python run_feature_selection.py
python audit_feature_noise.py        # 🔍 วินิจฉัยสัญญาณรบกวน (Multicollinearity & Drop-column)
python analyze_backtest_errors.py    # 🎲 Selective Parity (Microstructure Noise Filtering)
cd ..
```

### หรือสั่งรันการวิเคราะห์ภาพรวมจากโฟลเดอร์หลัก
```bash
python run_feature_selection.py      # Master Feature Selection ครบ 3 งาน
python audit_feature_noise.py        # Master Feature Noise Audit ครบ 3 งาน
python analyze_backtest_errors.py    # Master Diagnostic Error Analysis ครบทั้ง 2 หุ้น
```

---

## 💎 5. การวิเคราะห์ระดับมืออาชีพ (Advanced Quants & Practical Evaluation)

แต่ละ Task มีระบบวิเคราะห์เชิงลึกที่สอดคล้องกับพฤติกรรมตลาดจริง:

1. **Selective Trading Strategy (Confidence Filtering):**
   * **กลยุทธ์:** ไม่เปิดสถานะในวันไซด์เวย์ไร้ทิศทาง ($0.40 < P < 0.60$) โดยเข้าทำเฉพาะเมื่อโมเดลมีความมั่นใจสูง $P \ge 0.60$ (LONG) หรือ $P \le 0.40$ (SHORT)
   * **ผลลัพธ์เชิงประจักษ์:**
     * **ADVANC:** Win Rate พุ่งสูงขึ้นเป็น **73.44%** 🚀 (เมื่อ Confidence $\ge 60\%$, เทรด 128 วัน กรองทิ้ง 56 วัน)
     * **KBANK:** Win Rate พุ่งสูงขึ้นเป็น **73.98%** 🚀 (เมื่อ Confidence $\ge 65\%$, เทรด 123 วัน กรองทิ้ง 61 วัน)
2. **Calendar Anomalies & Dividend Effects:**
   * **Dividend Season (ก.พ.-เม.ย., ส.ค.-ก.ย. ช่วงขึ้น XD):** Win Rate สูงถึง **73.42% – 75.95%** จากแรงเก็งกำไรรับเงินปันผลและการปรับสมดุลราคา
   * **Monday Effect (Sentiment Reset):** ทิศทางราคาทำนายได้แม่นยำสูงถึง **75.68% – 78.38%**
   * **Friday Risk-Off:** สถาบันขายลดความเสี่ยงก่อนวันหยุดเสาร์-อาทิตย์ Win Rate อยู่ที่ **62.16% – 70.27%**
   * **Month-End Window Dressing:** สถาบันปรับพอร์ตสิ้นเดือน (วันที่ $\ge 25$) ส่งผลให้ความผันผวนสูงขึ้นและ Win Rate รายหุ้นลดลงเมื่อเทียบกับวันปกติ
3. **Diagnostic Error Analysis (`analyze_backtest_errors.py` ในแต่ละ Task):**
   * จำแนกสาเหตุของความผิดพลาดรายวันทาง Financial Machine Learning:
     * *Task 1:* ราคาปิดผันผวนต่างจาก 16:00 น. มาก (ATC Closing Volatility), Sideways Noise, Reversal Gap
     * *Task 2:* วันไซด์เวย์ไร้ทิศทาง (Sideways Noise $< 0.3\%$), Reversal Gap ช่วงปิดตลาด 16:00-16:30 น., High Volatility Spillover
     * *Task 3:* ATC Microstructure Noise (Near Random Walk 50/50), Tick Distortion จากรอบปันผล, สภาพคล่องเบาบาง
   * ส่งออกไฟล์รายงานสรุปรายวันอย่างละเอียด: `task1_price/backtest/error_analysis_{TICKER}.csv`, `task2_direction/backtest/error_analysis_{TICKER}.csv`, `task3_evenodd/backtest/error_analysis_{TICKER}.csv`

---

## 📚 6. เอกสารอ้างอิงสำคัญในโปรเจกต์
* [CN340_PROJECT_REPORT.md](CN340_PROJECT_REPORT.md): รายงานสรุปเชิงทฤษฎีและการประยุกต์ใช้ อธิบาย Data Management, Z-Score Normalization, SFS vs SBE และการคัดเลือกโมเดลอย่างละเอียด
* [Update_SUMMARY.md](Update_SUMMARY.md): ประวัติและรายละเอียดการอัปเดตระบบตั้งแต่ Update 1 ถึง 8

