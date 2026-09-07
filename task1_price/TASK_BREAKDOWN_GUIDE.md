# 📌 คู่มือการแบ่ง 3 Tasks และการทดลองรายบุคคล (CN340 Machine Learning Project)

ระบบได้รับการจัดโครงสร้างให้เรียบง่าย กระชับ และมุ่งเน้นที่ **การทดลอง Feature Engineering และการจูน Model** เป็นหลัก โดยแยกโฟลเดอร์การทำงานออกเป็น **3 Tasks อิสระ (Fully Modular Architecture)** ภายในแต่ละโฟลเดอร์มีเพียงโมดูล `features/`, `models/`, และสคริปต์ `run.py` เพื่อให้เพื่อนในทีมแต่ละคนโฟกัสกับการปรับแต่งโมเดลของตัวเองได้อย่างเต็มที่ ไม่ต้องเสียเวลากับฟังก์ชันส่วนเกิน

---

## 📂 โครงสร้างโฟลเดอร์ที่เรียบง่ายและคลีน (Lean Architecture)

```text
Stock trading/
├── data/                               # ชุดข้อมูล CSV ทั้งหมด
├── models/                             # 💾 โฟลเดอร์เก็บ Model Artifacts (.pkl) รวมทุก Task
│
├── task1_price/                        # 📈 Task 1: ทำนายราคาปิดจริง (Regression)
│   ├── features/                       # โฟลเดอร์ Feature Engineering เฉพาะ Task 1
│   │   ├── __init__.py
│   │   └── task_features.py            # Trend, Volatility, Lags, Return %
│   ├── models/                         # โฟลเดอร์โมเดลเฉพาะ Task 1
│   │   ├── __init__.py
│   │   └── model_factory.py            # RF, CatBoost, ANN, XGB, SVR, Ridge
│   ├── run.py                          # รัน Train / Validation / Test (คำนวณและวัดผลรวดเร็ว)
│   └── README.md                       # รายละเอียดโจทย์ & Benchmark Task 1
│
├── task2_direction/                    # 📊 Task 2: ทำนายทิศทางราคา ขึ้น/ลง (Classification)
│   ├── features/                       # โฟลเดอร์ Feature Engineering เฉพาะ Task 2
│   │   ├── __init__.py
│   │   └── task_features.py            # Oscillators (Stoch, CCI, RSI), Shadows
│   ├── models/                         # โฟลเดอร์โมเดลเฉพาะ Task 2
│   │   ├── __init__.py
│   │   └── model_factory.py            # RF, CatBoost, Stacking, ANN, SVM, Logistic
│   ├── run.py                          # รัน Train / Validation / Test (คำนวณและวัดผลรวดเร็ว)
│   └── README.md                       # รายละเอียดโจทย์ & Benchmark Task 2
│
└── task3_evenodd/                      # 🎲 Task 3: ทำนายราคาปิดคู่/คี่ (Classification)
    ├── features/                       # โฟลเดอร์ Feature Engineering เฉพาะ Task 3
    │   ├── __init__.py
    │   └── task_features.py            # Microstructure, Spread VWAP, Range
    ├── models/                         # โฟลเดอร์โมเดลเฉพาะ Task 3
    │   ├── __init__.py
    │   └── model_factory.py            # Shallow Regularized ANN, RF, CatBoost, SVM
    ├── run.py                          # รัน Train / Validation / Test (คำนวณและวัดผลรวดเร็ว)
    └── README.md                       # รายละเอียดโจทย์ & Benchmark Task 3
```

---

## 📋 ตารางสรุป 3 Tasks

| รายละเอียด | Task 1: ทำนายราคาปิดจริง | Task 2: ทำนายทิศทางราคา | Task 3: ทำนายเลขราคาคู่/คี่ |
| :--- | :--- | :--- | :--- |
| **ตัวแปรเป้าหมาย** | **`Y_Price` (Regression)** | **`Y_Direction` (Binary Classification)** | **`Y_EvenOdd` (Binary Classification)** |
| **คำสั่งรัน** | `cd task1_price && python run.py` | `cd task2_direction && python run.py` | `cd task3_evenodd && python run.py` |
| **มาตรวัดหลัก** | **RMSE & MAE (บาท / % Error)** | **Accuracy (%) & F1-Score** | **Accuracy (%) เทียบสุ่ม 50/50** |
| **กลุ่ม Features เด่น** | Trend (EMA5/10/20), Volatility (ATR, BB), Lagged Returns (1-3 วัน) | Oscillators (Stoch, CCI, RSI, MACD), ไส้เทียน (Shadow Ratio), Price Velocity | Microstructure (VWAP Spread, Vol Ratio), Tick Volatility (Garman-Klass, Parkinson) |
| **โมเดลผู้ชนะ (ADVANC)** | 🏆 **RandomForest** (RMSE 3.97 บ. / Error 0.87%) | 🏆 **RandomForest** (Accuracy **65.95%**) | 🏆 **SVM** (Accuracy **57.84%**) |
| **โมเดลผู้ชนะ (KBANK)** | 🏆 **CatBoost** (RMSE 2.34 บ. / Error 0.80%) | 🏆 **CatBoost** (Accuracy **68.65%**) | 🏆 **CatBoost** (Accuracy **52.97%** / F1 **65.61%**) |
| **ไฟล์บันทึกโมเดล** | `models/{TICKER}_task1_price_model.pkl` | `models/{TICKER}_task2_direction_model.pkl` | `models/{TICKER}_task3_evenodd_model.pkl` |

---

## 🚀 วิธีการทดลองและจูนโมเดลสำหรับสมาชิกในทีม

แต่ละคนเข้าไปโฟกัสเฉพาะงานของตัวเองได้ทันที:
```bash
# คนรับผิดชอบ Task 1:
cd task1_price
python run.py

# คนรับผิดชอบ Task 2:
cd task2_direction
python run.py

# คนรับผิดชอบ Task 3:
cd task3_evenodd
python run.py
```

* **ถ้าต้องการเพิ่ม/ปรับ Feature:** แก้ไขไฟล์ `features/engineering.py` ภายในโฟลเดอร์ Task นั้น
* **ถ้าต้องการจูน Hyperparameter โมเดล:** แก้ไขไฟล์ `models/model_factory.py` ภายในโฟลเดอร์ Task นั้น
* **ผลลัพธ์ Artifact (.pkl):** ระบบจะเซฟกลับมาที่โฟลเดอร์ `models/` ส่วนกลางที่เดิมโดยอัตโนมัติ
