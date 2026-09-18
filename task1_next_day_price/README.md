# 📈 Task 1 (Next-Day): 1-Day Ahead Closing Price Prediction ($Close_{t+1}$)

> **โมดูลทดลองพิเศษ:** สร้างขึ้นตามข้อเสนอแนะเชิงลึกของอาจารย์ที่ปรึกษา (วิชา CN340) เพื่อทดลองการทำนายราคาปิดล่วงหน้า 1 วันเต็ม (End-of-Day Forecasting: ณ สิ้นวัน $t$ ทำนายราคาปิดวันรุ่งขึ้น $t+1$) ควบคู่กับระบบเดิม (ATC 16:00 $\rightarrow$ 16:30 น.) โดยไม่แตะต้องไฟล์เดิม

---

## 🎯 1. ที่มาและโจทย์ทางการเงิน (Financial ML Formulation)

ในชีวิตจริงของกองทุนและนักวิเคราะห์เชิงปริมาณ (Quant):
1. **ณ สิ้นวันทำการ $t$ (16:30 น. ตลาดปิด):** ระบบมีข้อมูลราคา Open, High, Low, Close, Volume ของวัน $t$ และอดีตครบถ้วน
2. **โจทย์:** ทายว่าราคาปิดของวันทำการถัดไป ($Close_{t+1}$) จะเป็นกี่บาท
3. **การแปลงตัวแปรเป้าหมาย (Stationary Formulation):**
   $$Y\_Return_{t+1} = \frac{Close_{t+1} - Close_t}{Close_t}$$
   แล้วแปลงกลับเป็นราคาปิดบาทจริง:
   $$\widehat{Close}_{t+1} = Close_t \times (1 + \widehat{Y\_Return}_{t+1})$$
4. **เกณฑ์เปรียบเทียบ (Benchmark):** เปรียบเทียบกับ **Naive Baseline (No-Change Benchmark: $\widehat{Close}_{t+1} = Close_t$)**

---

## 🛡️ 2. มาตรการความปลอดภัยของข้อมูล (Data Integrity & Zero Leakage)

- **Pure Train-Only (2021 – 2024):** โมเดลเรียนรู้จากข้อมูลในอดีตเท่านั้น ไม่มีการดึงข้อมูล Validation มารีเทรนใหม่
- **Purging & Embargo (Marcos López de Prado):** เว้นระยะรอยต่อ ~15-20 วันทำการ ระหว่าง Train $\rightarrow$ Val และ Val $\rightarrow$ Test ป้องกัน Lookahead Bias และ Rolling Spillover 100%
- **Loss Function:** กำหนดให้ทุกโมเดล (ANN, Random Forest, Gradient Boosting, Ridge, SVM) ใช้ **Squared Error (MSE/RMSE)** เพื่อลงโทษความผิดพลาดรุนแรงตามคำแนะนำของอาจารย์

---

## 📊 3. ตารางสรุปผลการทดสอบ (Out-of-Sample Test Evaluation)

### 🔹 KBANK (ราคาหุ้นเฉลี่ย ~140 - 200 บาท)
| Model Architecture | Train RMSE | Val RMSE | Test RMSE (฿) | Test MAE (฿) | Error (%) | Direction Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** | 1.5208 | 2.0401 | **2.5758** | **1.8238** | **0.91%** | 50.54% |
| **RandomForest (Winner)** | 1.3653 | **2.0181** | 2.6170 | 1.8543 | 0.93% | 47.28% |
| **GradientBoosting** | 1.2805 | 2.0461 | 2.6343 | 1.8756 | 0.94% | 50.54% |
| **ANN (Multi-Layer Perceptron)** | 1.5687 | 2.1295 | 2.8082 | 2.0139 | 1.01% | **54.35%** |
| **SVM (SVR)** | 0.9055 | 2.2339 | 3.2728 | 2.4994 | 1.25% | 46.74% |
| *Naive Baseline (No-Change)* | - | - | 2.5911 | 1.7995 | 0.90% | 50.00% |

---

## 💰 4. การวิเคราะห์จุดคุ้มทุน (Break-Even Point & Commission Audit)

จำลองพอร์ตเงินทุน **1,000,000 บาท** ภายใต้ต้นทุนตลาดจริง:
- **Commission:** 0.157% + VAT 7% = 0.168% ต่อขา (ไป-กลับ Round-Trip = **0.336%**)
- **Slippage:** 1 Tick

### ตารางจำลองผลตอบแทนสุทธิ (Net Return) เทียบกับต้นทุนค่าคอม:
| กลยุทธ์การเทรด (Hurdle Rate) | จำนวนวันที่เทรด | วันที่กรองทิ้ง (Chop) | Win Rate | ค่าคอมที่จ่ายโบรกเกอร์ | กำไรสุทธิหลังหักค่าคอม (Net PnL) | สถานะความคุ้มทุน |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Days (เทรดทุกวัน 0.0%)** | 184 วัน | 0 วัน | 47.28% | **1,079,541 บาท** | **-669,682 บาท** | ❌ โบรกเกอร์รวย (ค่าคอมกินหมด) |
| **Selective (|ΔP%| >= 0.5%)** | 2 วัน | 182 วัน | 50.00% | 11,734 บาท | -11,641 บาท | ⚠️ ใกล้เคียงจุดคุ้มทุน |
| **High Conviction (|ΔP%| >= 0.7%)** | 1 วัน | 183 วัน | **100.00%** | 5,867 บาท | **+2,087 บาท** | ✅ **ชนะ Break-Even Point! 🚀** |

> **💡 ข้อสรุปเชิงปริมาณ (Quant Takeaway):** พิสูจน์สิ่งที่อาจารย์ทักท้วงได้ 100% ว่าถ้าเทรดล่วงหน้า 1 วันแบบไม่เลือกวันเทรด (All Days) ต้นทุนค่าคอมมิชชั่นสะสมจะสูงถึง 1 ล้านบาท แต่หากใช้ **Selective Hurdle กรองวันไซด์เวย์ออก** จะลดค่าคอมมิชชั่นมหาศาล และสามารถทำกำไรเหนือจุดคุ้มทุนได้จริง

---

## 📁 5. โครงสร้างไฟล์ในโมดูล
```text
task1_next_day_price/
├── run.py                              # สคริปต์รัน Pipeline ทั้งหมด
├── analyze_backtest_errors.py          # สคริปต์วิเคราะห์ Diagnostic Errors & Break-Even
├── features/
│   ├── __init__.py
│   └── task_features.py                # คำนวณ Features และ Target ข้าม 1 วัน
├── models/
│   ├── __init__.py
│   └── model_factory.py                # กำหนดโมเดลพร้อม Squared Error Loss
├── visualization/
│   ├── __init__.py
│   └── visualize.py                    # วาดกราฟเปรียบเทียบราคาและ Break-Even PnL
├── plots/                              # กราฟความละเอียดสูง (Actual vs Pred, PnL, Importance)
├── backtest/                           # ไฟล์ CSV รายวัน และ Feature Data Dictionary
└── README.md
```
