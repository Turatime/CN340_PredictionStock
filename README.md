# 📈 โครงงานพัฒนาโมเดล Machine Learning ทำนายราคาหุ้น (ADVANC & KBANK)
> **วิชา CN340 Machine Learning Project**

โปรเจกต์พัฒนาโมเดลปัญญาประดิษฐ์และ Machine Learning เพื่อทำนายทิศทางและราคาหุ้น **ADVANC** และ **KBANK** ณ เวลา 16:00 น. ก่อนตลาดปิดทำการ โดยใช้ข้อมูลย้อนหลัง 5 ปี (ปี 2021 – 2026) ตามมาตรฐานสากล Financial Machine Learning

---

## 🎯 1. โจทย์และขอบเขตของโปรเจกต์ (Project Scope & Requirements)

ทำนายผลลัพธ์ของหุ้น 2 ตัว (**ADVANC** และ **KBANK**) ก่อนตลาดปิด (ณ เวลา 16:00 น.) โดยแบ่งออกเป็น **3 โมเดลย่อย (3 Targets)** แยกตามโจทย์:

1. **Classification 1 (`Y_EvenOdd`):** ทำนายราคาปิดสิ้นวันว่าเป็น **เลขคู่ (1)** หรือ **เลขคี่ (0)** (คำนวณจาก Tick Size ของแต่ละหุ้น)
2. **Classification 2 (`Y_Direction`):** ทำนายทิศทางราคาปิดเทียบกับวันก่อนหน้าว่า **ขึ้น (1)** หรือ **ลง (0)**
3. **Regression (`Y_Price`):** ทำนายราคาปิดของวันนั้นแบบราคาจริง (**Exact Price**)

### ⚠️ เงื่อนไขสำคัญ
* **เวลาตัดข้อมูล:** ใช้ข้อมูลถึงแค่เวลา **16:00 น.** (ก่อนตลาดปิดประมาณ 30 นาที) **ห้ามใช้ราคาปิดสิ้นวัน (16:30 น.) มาเป็น Feature เด็ดขาด**
* **เป้าหมายความแม่นยำ:** ค่า Accuracy ต้องไม่ต่ำกว่า **50%**
* **อัลกอริทึมที่ต้องใช้:** ต้องเปรียบเทียบอย่างน้อย 3 อัลกอริทึม โดยบังคับให้มี **ANN (Artificial Neural Network / MLP)** อย่างน้อย 1 ตัว ร่วมกับ **XGBoost / Gradient Boosting** และ **Random Forest**

---

## 📅 2. การแบ่งข้อมูล (Time Series Split Strategy)

แบ่งข้อมูลตามอนุกรมเวลา (Time Series Split) ย้อนหลัง 5 ปี (สัดส่วนทองคำ **70% Train / 15% Val / 15% Test**) ตามมาตรฐาน Financial ML เพื่อป้องกัน Data Leakage และ Regime Shift:

| ชุดข้อมูล | ช่วงเวลาที่กำหนด (Date Range) | จำนวนแถว | สัดส่วน (%) | วัตถุประสงค์การใช้งาน |
| :--- | :---: | :---: | :---: | :--- |
| **Train Set** | **4 ม.ค. 2021 – 30 ธ.ค. 2024** | 968 วัน | **70.4%** | ให้โมเดลเรียนรู้โครงสร้างและพฤติกรรมราคาย้อนหลัง 4 ปีเต็ม |
| **Validation Set** | **2 ม.ค. 2025 – 31 ต.ค. 2025** | 202 วัน | **14.7%** | ใช้ทำ Early Stopping และจูน Hyperparameters ข้าม 4 ไตรมาส |
| **Test Set** | **3 พ.ย. 2025 – 28 ส.ค. 2026** | 205 วัน | **14.9%** | ทดสอบวัดผลเสมือนจริง 10 เดือนล่าสุด ก่อนลงสนามทำนายจริง |
| 🚀 **Live Trading** | **26 ก.ย. 2026 – 26 ต.ค. 2026** | 1 เดือน | - | นำระบบและโมเดลที่ผ่านการพิสูจน์ไปรันซื้อขายจริงสดๆ |

---

## 📊 3. Flowchart ภาพรวมระบบ (System Architecture & Pipeline)

```mermaid
graph TD
    %% 1. Data Collection & Intraday Filtering
    subgraph S1 ["1. Data Collection & Filtering"]
    A["Yahoo Finance / Intraday 15m Data"] --> B[("Raw Data CSV")]
    B --> C["รวมข้อมูลยาว 5 ปี 2021-2026"]
    C --> D["กรองข้อมูลใช้ถึงแค่เวลา 16:00 น. เท่านั้น<br/>Strict <= 16:00 Constraint"]
    end

    %% 2. Feature Engineering
    subgraph S2 ["2. Feature Engineering & Target Generation"]
    D --> E["สร้างตัวแปร X ณ 16:00 น. 25 Indicators<br/>RSI, MACD, EMA, Volatility, Lag Features"]
    D --> F["สร้างตัวแปร Y แยก 3 โจทย์<br/>Y_Price, Y_Direction, Y_EvenOdd"]
    E --> G["รวมเป็นตารางสมบูรณ์ & ตัดค่าว่าง NaN"]
    F --> G
    end

    %% 3. Time Series Split
    subgraph S3 ["3. Time Series Split Strategy"]
    G --> H["Train Set: 2021 - 2024 70.4%"]
    G --> I["Validation Set: ม.ค. - ต.ค. 2025 14.7%"]
    G --> J["Test Set: พ.ย. 2025 - ส.ค. 2026 14.9%"]
    end

    %% 4. Model Training & Tuning
    subgraph S4 ["4. Model Training & Evaluation"]
    H --> K("Train 3x3 Experiment Matrix<br/>ANN, XGBoost, Random Forest")
    K --> L{"จูน Hyperparameters & Scaling<br/>ด้วย Validation Set"}
    I --> L
    L --> M["วัดผล Accuracy > 50% & RMSE<br/>ด้วย Test Set"]
    J --> M
    end

    %% 5. Deployment / Live Trading
    subgraph S5 ["5. Deployment & Live Trading (26 ก.ย. - 26 ต.ค.)"]
    N["ดึงราคา Intraday 15m สด ณ 16:00 น."] --> O["รันผ่าน Feature Pipeline ให้อัตโนมัติ"]
    O --> P("ส่งเข้าโมเดลที่เสร็จสมบูรณ์ใน models/")
    P --> Q1["Output 1: ทายราคาปิด Exact Price"]
    P --> Q2["Output 2: ทายทิศทาง ขึ้น/ลง"]
    P --> Q3["Output 3: ทายเลขราคา คู่/คี่"]
    end

    M -.->|โมเดลพร้อมส่งออก| N
```

---

## 🛠️ 4. วิธีติดตั้งและรันโปรเจกต์ (Installation & Execution Guide)

### ขั้นตอนที่ 1: เตรียม Virtual Environment และติดตั้ง Dependencies

เปิด Terminal ในโฟลเดอร์โปรเจกต์ แล้วรันคำสั่ง:

```bash
# 1. สร้าง Virtual Environment
python -m venv .venv

# 2. เปิดใช้งาน Virtual Environment
# สำหรับ macOS / Linux:
source .venv/bin/activate
# สำหรับ Windows (PowerShell):
# .venv\Scripts\Activate.ps1

# 3. ติดตั้ง Package ทั้งหมด
pip install -r requirements.txt
```

---

### ขั้นตอนที่ 2: รันการเทรนและสร้างโมเดล (Train Pipeline)

เพื่อเทรนโมเดลด้วยข้อมูล Train + Validation (ปี 2021–2025 Oct) และสร้างไฟล์ Artifacts เก็บไว้ในโฟลเดอร์ `models/`:

```bash
python train_train_val_combined.py
```

---

### ขั้นตอนที่ 3: รันการ Backtest และวิเคราะห์ผลลัพธ์รายวัน (Error Analysis)

เพื่อวัดผลบน Test Set (ปี 2025 Nov – 2026 Aug) และสร้างรายงานผลลัพธ์รายวันในโฟลเดอร์ `backtest/`:

```bash
python analyze_backtest_errors.py
```

---

### ขั้นตอนที่ 4: สร้างภาพกราฟวิเคราะห์สำหรับนำเสนอ (Visualization Dashboard)

เพื่อสร้างภาพกราฟแสดงผลราคาทำนาย, 10 อันดับ Feature Importance และตารางสรุป Win Rate % เก็บไว้ในโฟลเดอร์ `backtest/plots/`:

```bash
python generate_visualizations.py
```

---

## 🛡️ 4.1 ขั้นตอนการปรับแก้โมเดลที่ถูกต้อง (Safe Iterative Tuning Loop)

เพื่อป้องกันปัญหา **Test Set Overfitting** และ **Data Leakage** 100% การปรับจูนโมเดล (Hyperparameter Tuning) และการทดลอง Feature ใหม่ทั้งหมด ต้องปฏิบัติตามวนลูปขั้นตอนมาตรฐานดังนี้:

```text
[1. ตั้งสมมติฐานปรับแก้] ──► [2. แก้โค้ดใน src/models.py / features.py] ──► [3. วัดผลบน Validation Set (src/pipeline.py)]
                                                                                        │
                                  ┌─────────────────────────────────────────────────────┴─────────────────────────────────────────────────────┐
                                  ▼                                                                                                           ▼
                     ❌ ถ้า Validation Score "แย่ลง"                                                                       🟢 ถ้า Validation Score "ดีขึ้น"
                        ➔ ถอยกลับ (Rollback)                                                                                  ➔ บันทึกพารามิเตอร์ผู้ชนะไว้
                                                                                                                                        │
                                                                                                                                        ▼
                                                                                                                           [4. Re-fit ข้อมูล Train+Val]
                                                                                                                           (train_train_val_combined.py)
                                                                                                                                        │
                                                                                                                                        ▼
                                                                                                                           [5. Final Test Set Benchmark]
                                                                                                                           (analyze_backtest_errors.py)
```

### 📌 กฎเหล็ก 3 ข้อของการปรับแก้โมเดล (Methodology Rules):
1. **Validation Loop:** การทดลองปรับจูน Feature ใหม่ หรือเปลี่ยน Hyperparameter ต้องวัดผลเปรียบเทียบบน **Validation Set (ม.ค. – ต.ค. 2025)** เท่านั้น
2. **No Test Peeking:** ห้ามนำผลการ Backtest บน Test Set กลับมาใช้ชี้นำการแก้โค้ดเด็ดขาด เพื่อรักษาความสะอาดบริสุทธิ์ของชุดทดสอบ
3. **Deployment Retraining:** เมื่อได้โมเดลผู้ชนะที่ผ่าน Validation Set เรียบร้อยแล้ว ค่อยนำข้อมูล Train + Validation มารวมกัน Re-fit โมเดลผู้ชนะนั้นก่อนนำไปประเมินผลบน Test Set เป็นขั้นตอนสุดท้ายเพียงครั้งเดียว

---

## 📁 5. โครงสร้างไฟล์ในโปรเจกต์ (Project Directory Structure)

```text
Stock trading/
├── README.md                          # เอกสารอธิบายโปรเจกต์ คู่มือและ Flowchart
├── EXECUTIVE_REPORT.md                # รายงานสรุปผลฉบับผู้บริหารและสรุปผลวิจัย
├── requirements.txt                   # รายชื่อ Python Packages สำคัญที่ต้องใช้
├── train_train_val_combined.py        # สคริปต์หลักสำหรับรวม Train+Val และฝึกโมเดล
├── analyze_backtest_errors.py         # สคริปต์หลักสำหรับ Backtest และ Error Analysis รายวัน
├── generate_visualizations.py         # สคริปต์หลักสำหรับสร้างภาพกราฟนำเสนอ PNG
├── src/                               # ซอร์สโค้ดหลักของระบบ
│   ├── features.py                    # โมดูลคำนวณ 25 Technical Indicators ณ เวลา 16:00 น.
│   ├── models.py                      # โมดูลนิยาม ANN, XGBoost, Random Forest
│   └── pipeline.py                    # โมดูลคุม Time Series Split และประเมินผล
├── backtest/                          # โฟลเดอร์เก็บรายงานผล Backtest และภาพกราฟนำเสนอ
│   ├── error_analysis_ADVANC.csv      # รายงาน Backtest รายวัน + สาเหตุที่ผิด (ADVANC)
│   ├── error_analysis_KBANK.csv       # รายงาน Backtest รายวัน + สาเหตุที่ผิด (KBANK)
│   └── plots/                         # โฟลเดอร์เก็บภาพกราฟนำเสนอ (.png)
├── data/                              # โฟลเดอร์เก็บไฟล์ข้อมูล CSV
│   ├── ADVANC_train_2021_2024.csv     # ข้อมูล Train ADVANC (2021-2024)
│   ├── ADVANC_val_2025_Jan_Oct.csv    # ข้อมูล Validation ADVANC (2025 Jan-Oct)
│   ├── ADVANC_test_2025_Nov_2026_Aug.csv # ข้อมูล Test ADVANC (2025 Nov - 2026 Aug)
│   ├── KBANK_train_2021_2024.csv      # ข้อมูล Train KBANK (2021-2024)
│   ├── KBANK_val_2025_Jan_Oct.csv     # ข้อมูล Validation KBANK (2025 Jan-Oct)
│   └── KBANK_test_2025_Nov_2026_Aug.csv # ข้อมูล Test KBANK (2025 Nov - 2026 Aug)
└── models/                            # โฟลเดอร์เก็บโมเดลสำเร็จรูป (.pkl) สำหรับใช้วันพรีเซนต์
```
