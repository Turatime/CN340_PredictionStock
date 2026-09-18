# 📈 โครงงานพัฒนาโมเดล Machine Learning ทำนายราคาหุ้น (ADVANC & KBANK)
> **วิชา CN340 Machine Learning Project**  
> มหาวิทยาลัยธรรมศาสตร์

ระบบปัญญาประดิษฐ์และ Financial Machine Learning ขั้นสูงสำหรับการวิเคราะห์และทำนายพฤติกรรมราคาหุ้น **ADVANC** (กลุ่มสื่อสารโทรคมนาคม) และ **KBANK** (กลุ่มธนาคารพาณิชย์) ทั้งในมิติ **Same-Day (ATC 16:00 ➡️ 16:30 น.)** และ **Next-Day (พยากรณ์ล่วงหน้า 1 วันทำการ T+1)** อิงตามมาตรฐานสากลด้าน Quantitative Finance พร้อมผสานสถาปัตยกรรม **3-Fold Rolling Window Walk-Forward Validation (WFV)** กำจัด Data Leakage และ Look-ahead Bias 100%

---

## 🎯 1. ขอบเขตและโครงสร้าง 6 งานหลัก (6 Dedicated Modular Tasks)

ระบบถูกออกแบบให้แยกสถาปัตยกรรมออกเป็น **6 โฟลเดอร์งานอิสระ (6 Dedicated Tasks)** แต่ละงานมี Pipeline, ฟีเจอร์, โมเดล, กลยุทธ์ และการวิเคราะห์ข้อผิดพลาดเฉพาะตัว:

```text
Stock trading/
├── task1_price/                       # 📈 TASK 1: Closing Price Regression (Same-Day 16:00 -> 16:30)
│   ├── run.py                         # 3-Fold Rolling WFV Runner + Diagnostic Error Audit
│   ├── features/                      # Trend, Volatility, Lags, Microstructure
│   ├── models/                        # RandomForest, CatBoost, ANN, Ridge, XGBoost
│   ├── visualization/                 # กราฟ Actual vs Pred, Features Importance
│   ├── backtest/                      # analyze_backtest_errors.py, Error Analysis Reports
│   ├── plots/                         # กราฟความละเอียดสูง (.png)
│   └── README.md                      # คู่มือสรุปผลลัพธ์ประจำ Task 1
│
├── task2_direction/                   # 🎯 TASK 2: Direction Classification (Same-Day Up/Down)
│   ├── run.py                         # 3-Fold Rolling WFV Runner + Selective Conviction Backtest
│   ├── features/                      # Technical Momentum, Price Action, RSI, MACD, Shadows
│   ├── models/                        # RandomForest, CatBoost, ANN, LogisticRegression
│   ├── visualization/                 # Confusion Matrix, ROC Curves, Probability Distributions
│   ├── backtest/                      # analyze_backtest_errors.py, Calendar Anomalies
│   ├── plots/                         # กราฟความละเอียดสูง (.png)
│   └── README.md                      # คู่มือสรุปผลลัพธ์ประจำ Task 2
│
├── task3_evenodd/                     # 🎲 TASK 3: Even/Odd Parity Classification (Same-Day Parity)
│   ├── run.py                         # 3-Fold Rolling WFV Runner + Microstructure Noise Audit
│   ├── features/                      # Microstructure Spreads, Tick Ratios, Shadow Pressures
│   ├── models/                        # LogisticRegression, SVM, ANN, CatBoost, XGBoost
│   ├── visualization/                 # Confusion Matrix, Feature Importance Curves
│   ├── backtest/                      # analyze_backtest_errors.py, Parity Breakdown
│   ├── plots/                         # กราฟความละเอียดสูง (.png)
│   └── README.md                      # คู่มือสรุปผลลัพธ์ประจำ Task 3
│
├── task1_next_day_price/              # 🚀 TASK 1 (Next-Day): T+1 Close Price Forecasting
│   ├── run.py                         # 3-Fold Rolling WFV + Brokerage Fee Break-Even Audit
│   ├── features/                      # Overnight Gaps, Macro Return, Moving Average Multi-Scales
│   ├── models/                        # Ridge, RandomForest, GradientBoosting, ANN
│   ├── visualization/                 # Actual vs Predicted T+1 Curves
│   ├── backtest/                      # analyze_backtest_errors.py, Profit-Leak Analysis
│   ├── plots/                         # กราฟผลลัพธ์ (.png)
│   └── README.md                      # คู่มือสรุปผลลัพธ์ประจำ Task 1 Next-Day
│
├── task2_next_day_direction/          # 🚀 TASK 2 (Next-Day): T+1 Direction Classification (Up/Down)
│   ├── run.py                         # 3-Fold Rolling WFV + Conviction Profitability Backtest
│   ├── features/                      # Direction Momentum Lags, Volatility Regimes, VWAP Gaps
│   ├── models/                        # LogisticRegression, RandomForest, GradientBoosting, ANN
│   ├── visualization/                 # Next-Day Confusion Matrix & Win Rates
│   ├── backtest/                      # analyze_backtest_errors.py, PnL Slippage Breakdown
│   ├── plots/                         # กราฟผลลัพธ์ (.png)
│   └── README.md                      # คู่มือสรุปผลลัพธ์ประจำ Task 2 Next-Day
│
├── task3_next_day_evenodd/            # 🚀 TASK 3 (Next-Day): T+1 Even/Odd Parity Classification
│   ├── run.py                         # 3-Fold Rolling WFV + Financial Econometrics Proof
│   ├── features/                      # Fractional Ticks, Autoregressive Parity, Calendar Seasonality
│   ├── models/                        # LogisticRegression, GradientBoosting, SVM, ANN
│   ├── visualization/                 # Confusion Matrix & Feature RFE Efficiency
│   ├── backtest/                      # analyze_backtest_errors.py, 50/50 Random Walk Proof
│   ├── plots/                         # กราฟผลลัพธ์ (.png)
│   └── README.md                      # คู่มือสรุปผลลัพธ์ประจำ Task 3 Next-Day
│
├── paper_trading/                     # 🚀 MODULE: Live Paper Trading Engine & Audit Trail
│   ├── paper_trader.py                # Live/Simulate Daily Trading CLI (Yahoo Finance API)
│   ├── README.md                      # คู่มือการรัน Paper Trading ชาเลนจ์ 1 เดือน (28 ก.ย. - 28 ต.ค.)
│   └── logs/                          # สมุดบันทึกธุรกรรม paper_trading_ledger.csv & portfolio_state.json
│
├── data/                              # ชุดข้อมูลย้อนหลัง 5 ปี (Full CSV 2021-2026, Split CSVs)
├── models/                            # บันทึก Production Model Artifacts (.pkl)
├── requirements.txt                   # รายการ Python Packages ที่จำเป็น
├── CN340_PROJECT_REPORT.md            # รายงานสรุปเชิงทฤษฎีและการประยุกต์ใช้ตามเกณฑ์ CN340
└── ADVISOR_DEFENSE_AND_AUDIT_GUIDE.md # คู่มือตอบข้อซักถามและแนวทางป้องกันคำถามเชิงลึก
```

---

## 🛡️ 2. สถาปัตยกรรม Walk-Forward Validation & การป้องกัน Data Leakage

ระบบได้เปลี่ยนผ่านจาก Single Split แบบเดิม สู่ **3-Fold Rolling Window Walk-Forward Validation (WFV)** เพื่อจำลองสถานการณ์การลงทุนจริงในตลาดหลักทรัพย์ (Real-World Institutional Simulation):

```
[ข้อมูลเต็ม 2021-2026: ~1,375 วันเทรด]
  │
  ├─ Fold 1: Train 2021-2023 (699 วันหลัง Embargo)  ──► Test OOS: 2024 (243 วัน) [Recovery & Inflation Shock]
  ├─ Fold 2: Train 2022-2024 (722 วันหลัง Embargo)  ──► Test OOS: 2025 (242 วัน) [Bear to Bull Expansion]
  └─ Fold 3: Train 2023-2025 (723 วันหลัง Embargo)  ──► Test OOS: 2026 (165 วัน) [High Interest Rate & Late Bull]
  ─────────────────────────────────────────────────────────────────────────────
  🌟 รวมระยะเวลา Out-of-Sample (OOS) ต่อเนื่อง: 649 - 650 วันเทรด (2024 - 2026) โดยไม่มีช่องว่าง
```

### 🔒 มาตรการขจัด Data Leakage และ Look-ahead Bias 4 ประการ:
1. **Model Selection via Inner Validation:**
   * ในแต่ละ Fold โมเดล **ไม่มีสิทธิ์เห็นชุดข้อสอบ Test Fold** เพื่อเลือกผู้ชนะ
   * ชุด Train (~725 วัน) ถูกแบ่งย่อยเป็น Inner Train (80%) และ Inner Val (20%)
   * โมเดลที่ชนะบน Inner Val จะถูก Retrain บน Full Train Window ก่อนนำไปทำนายบน Test Set เพียง **ครั้งเดียว**
2. **Purging & Embargo Guard (5 Trading Days Buffer):**
   * บังคับตัดทิ้ง 5 วันทำการสุดท้ายของ Train Window ก่อนเข้าสู่ Test Set (~1 สัปดาห์) ในทุก Fold
   * ป้องกันการรั่วไหลของข้อมูลข้ามช่วงเวลาจาก Autoregressive Signals, Multi-day Moving Averages และ Microstructure Memory ตามหลักการของ Marcos López de Prado
3. **Causal Indicator Pre-computation:**
   * ตัวชี้วัดทางเทคนิคทั้งหมด (Technical Indicators, Moving Averages, RSI, MACD, ATR) คำนวณแบบ Causal บน Full Time Series ล่วงหน้า แล้วตัดกรอบเวลาตาม Date Boundaries
   * ส่งผลให้ **ไม่มีการสูญเสียแถว Warmup (เช่น 20 วันแรกของปี 2024/2025/2026) ในชุด Test Set แม้แต่วันเดียว** และไม่มีข้อมูลอนาคตรั่วไหล
4. **Strict Scaling Boundary:**
   * `StandardScaler` ถูกสั่ง `fit()` บนชุดข้อมูล Train ของแต่ละ Fold เท่านั้น และนำ `transform()` ไปใช้กับชุด Test Fold เพื่อป้องกัน Distribution Leakage

---

## 📊 3. ตารางสรุปผลการทดสอบ 3-Fold Walk-Forward Validation (Comprehensive Benchmark)

ผลการทดสอบ Out-of-Sample จริงต่อเนื่อง **649 – 650 วันเทรด (มกราคม 2024 – สิงหาคม 2026)** ครอบคลุมทั้ง 6 Tasks:

### 🔹 กลุ่มที่ 1: Same-Day Tasks (วิเคราะห์ ณ เวลา 16:00 น. ทำนายราคาปิด 16:30 น.)
| โจทย์ (Task) | หุ้น | Baseline เปรียบเทียบ | โมเดลชนะเลิศ (Adaptive WFV) | ผลการทดสอบเฉลี่ย (Mean ± Std) | ไฮไลท์และกลยุทธ์ทำกำไร (Quant Insights) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Task 1: ทำนายราคาปิดจริง (Exact Price)** | **ADVANC** | Naive RMSE: 3.659 บ. | 🏆 **RandomForest / Ridge** | **RMSE: 3.299 ± 0.98 บ.** (MAE: 2.432 บ.) | 🟢 **Direction Acc (pooled) = 62.92%** เอาชนะ Naive RMSE ได้ +0.35 บ. | Selective (≥0.2-0.4%): พลิกเป็น**กำไรสุทธิบวกจริง**หลังหักค่าธรรมเนียม |
| **Task 1: ทำนายราคาปิดจริง (Exact Price)** | **KBANK** | Naive RMSE: 1.967 บ. | 🏆 **Ridge / CatBoost** | **RMSE: 1.655 ± 0.79 บ.** (MAE: 1.194 บ.) | 🟢 **Direction Acc (pooled) = 65.85%** เอาชนะ Naive RMSE ได้ +0.28 บ. | Selective ยังขาดทุนสุทธิ เพราะ Tick Size สัมพัทธ์สูงกว่า ADVANC มาก |
| **Task 2: ทิศทางราคา (Direction Up/Down)** | **ADVANC** | Random 50% / Naive Majority 59.1% | 🏆 **StackingEnsemble / XGBoost** | **Acc: 65.94 ± 9.46%** (F1: 53.88%) | 🟢 **Pooled Acc = 66.15%** ชนะ Majority Baseline +6.46% |
| **Task 2: ทิศทางราคา (Direction Up/Down)** | **KBANK** | Random 50% / Naive Majority 58.0% | 🏆 **RandomForest / XGBoost / LogReg** | **Acc: 69.43 ± 8.42%** (F1: 61.62%) | 🟢 **Pooled Acc = 69.85%** ชนะ Majority Baseline +11.38% |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **ADVANC** | Random 50% / Naive Majority 54.2% | 🏆 **CatBoost / ANN** | **Acc: 48.98 ± 5.37%** (F1: 57.03%) | 🟡 **Pooled Acc = 48.46%** ต่ำกว่า Random 50/50 เล็กน้อย (-1.54%) ยืนยัน Microstructure Noise |
| **Task 3: ราคาลงท้าย คู่/คี่ (Even/Odd)** | **KBANK** | Random 50% / Naive Majority 41.7% | 🏆 **ANN / XGBoost / RandomForest** | **Acc: 48.06 ± 0.86%** (F1: 41.95%) | 🟡 **Pooled Acc = 48.15%** ต่ำกว่า Random 50/50 เล็กน้อย (-1.85%) ยืนยัน Microstructure Noise |

---

### 🔹 กลุ่มที่ 2: Next-Day Tasks (พยากรณ์ล่วงหน้า 1 วันทำการเต็ม $T+1$)
| โจทย์ (Task) | หุ้น | Baseline เปรียบเทียบ | โมเดลชนะเลิศ (Adaptive WFV) | ผลการทดสอบเฉลี่ย (Mean ± Std) | ไฮไลท์และกลยุทธ์ทำกำไร (Quant Insights) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Task 1: ราคาปิดวันถัดไป (T+1 Close Price)** | **ADVANC** | Naive RMSE: 3.662 บ. | 🏆 **RandomForest / Ridge** | **RMSE: 3.711 ± 1.089 บ.** (MAE: 2.708 บ.) | 🟡 Pooled RMSE ใกล้เคียง Naive (-0.05 บ.) — ทำนายราคาข้ามคืน (T+1) ยากกว่า Same-Day ชัดเจน |
| **Task 1: ราคาปิดวันถัดไป (T+1 Close Price)** | **KBANK** | Naive RMSE: 1.969 บ. | 🏆 **RandomForest** | **RMSE: 1.973 ± 0.670 บ.** (MAE: 1.386 บ.) | 🟡 Pooled RMSE แทบเท่า Naive (-0.004 บ.) — ใกล้เคียง Random Walk บนขอบฟ้าเวลา T+1 |
| **Task 2: ทิศทางวันถัดไป (T+1 Up/Down)** | **ADVANC** | Random 50% / Naive Majority 59.2% | 🏆 **RandomForest** | **Acc: 57.49 ± 7.73%** (F1: 14.64%) | 🟡 Pooled Acc 58.40% เหนือ Random 50% แต่ F1 ต่ำมาก (15.09%) เอนเอียงไปทาง Majority Class |
| **Task 2: ทิศทางวันถัดไป (T+1 Up/Down)** | **KBANK** | Random 50% / Naive Majority 57.9% | 🏆 **ANN / RandomForest / LogReg** | **Acc: 56.43 ± 1.08%** (F1: 26.85%) | 🟡 Pooled Acc 56.55% เหนือ Random 50% เล็กน้อย F1 ยังต่ำ (26.94%) |
| **Task 3: คู่/คี่วันถัดไป (T+1 Even/Odd)** | **ADVANC** | Random 50% / Naive Majority 54.3% | 🏆 **ANN / LogReg / SVM** | **Acc: 52.32 ± 1.84%** (F1: 60.03%) | 🟡 Pooled Acc 52.08% ใกล้เคียง Random 50/50 ยืนยัน Microstructure Noise |
| **Task 3: คู่/คี่วันถัดไป (T+1 Even/Odd)** | **KBANK** | Random 50% / Naive Majority 41.8% | 🏆 **GradientBoosting / ANN** | **Acc: 50.40 ± 5.54%** (F1: 55.93%) | 🟡 Pooled Acc 50.08% แทบเท่า Random 50/50 พอดี — พิสูจน์ว่าเป็น Pure Noise |

---

## 🛠️ 4. วิธีสั่งรันระบบและประเมินผล (Quick Execution Guide)

สามารถสั่งรันแต่ละ Task ผ่านคำสั่งเดียว ระบบจะดำเนินการ 3-Fold Walk-Forward Validation, Inner Validation Model Selection, สร้างกราฟความละเอียดสูง และวิเคราะห์ Diagnostic Backtest Error โดยอัตโนมัติ:

```bash
# 🔹 รัน Same-Day Tasks (16:00 -> 16:30 น.)
python3 task1_price/run.py             # 📈 Task 1: Closing Price Regression
python3 task2_direction/run.py         # 🎯 Task 2: Up/Down Direction Classification
python3 task3_evenodd/run.py           # 🎲 Task 3: Even/Odd Parity Classification

# 🔹 รัน Next-Day Tasks (พยากรณ์ล่วงหน้า 1 วันทำการ T+1)
python3 task1_next_day_price/run.py    # 📈 Task 1 Next-Day: 1-Day Ahead Price & PnL Break-Even
python3 task2_next_day_direction/run.py# 🎯 Task 2 Next-Day: 1-Day Ahead Direction & Selective Win Rate
python3 task3_next_day_evenodd/run.py  # 🎲 Task 3 Next-Day: 1-Day Ahead Parity & Microstructure Audit

# 🔹 รัน Live Paper Trading ชาเลนจ์ 1 เดือน (28 ก.ย. - 28 ต.ค.)
python3 paper_trading/paper_trader.py --ticker ALL --mode live       # รันดึงราคาจริงผ่าน Yahoo Finance API
python3 paper_trading/paper_trader.py --ticker ALL --mode simulate   # รันจำลองบนข้อมูลล่าสุด
```

---

## 💡 5. การวิเคราะห์ระดับมืออาชีพ (Advanced Quants & Practical Evaluation)

1. **Selective Trading Strategy (Confidence Filtering):**
   * ตลาดจริงมีต้นทุนค่าคอมมิชชันและ Slippage ดังนั้น การเทรดทุกวันจะนำไปสู่ Negative Expectancy
   * การนำ **Confidence Threshold** เข้ามาคัดกรองสัญญาณใน Task 2 (Same-Day) ดัน **Win Rate ขึ้นสู่ 73.5% – 75.3%** ที่ Confidence $\ge 60\text{-}65\%$ ได้จริง แต่ **Net Return หลังหักค่าธรรมเนียมยังคงติดลบทุก Threshold ที่ทดสอบ** (Win Rate สูงไม่ได้แปลว่ากำไรสุทธิเป็นบวกเสมอไป เพราะขนาดการเคลื่อนไหวเฉลี่ยรายวันยังเล็กกว่าต้นทุนเสียดทาน 0.34-0.67% ต่อรอบ) — ตรงข้ามกับ Task 1 (Price Regression) ที่กรอง Hurdle $|\Delta P\%| \ge 0.2\text{-}0.4\%$ แล้วพลิกเป็น**กำไรสุทธิบวกจริง**ได้ในหุ้น ADVANC เพราะเข้าเทรดเฉพาะวันที่คาดว่าราคาขยับชัดเจนพอจะคุ้มค่าธรรมเนียม ไม่ใช่แค่ทายทิศทางถูก
2. **Microstructure Noise vs Trend Drift (ตอบข้อซักถามอาจารย์):**
   * ใน Task 1 และ Task 2 โมเดลสามารถจับทิศทางราคาและส่วนต่างระหว่างวันได้อย่างมีนัยสำคัญทางสถิติ เนื่องจากมีแรงผลักดันจาก Economic Fundamentals และ Order Flow
   * ในทางตรงกันข้าม Task 3 (เลขคู่/คี่) มีพฤติกรรมเป็น Random Walk (50/50) เนื่องจากราคาปิดระดับเศษสตางค์ถูกขับเคลื่อนด้วยอัลกอริทึมจับคู่ออเดอร์แบบสุ่มในช่วงปิดตลาด ATC ซึ่งเป็นธรรมชาติของ Microstructure ของตลาดหุ้นไทย
3. **Calendar Anomalies & Market Regimes:**
   * **Dividend Season (ขึ้นเครื่องหมาย XD):** ความแม่นยำสูงเป็นพิเศษจากแบบแผนการปรับตัวของราคาก่อนและหลังปันผล
   * **Month-End Window Dressing:** สถาบันปรับพอร์ตส่งผลให้ความผันผวนสูงขึ้นและราคาปิดมีแนวโน้มกระจุกตัวในช่องราคาเฉพาะ
4. **Transaction Cost Realities, Break-Even & Max Drawdown (MDD %):**
   * ระบบคำนวณและแสดงตาราง Quantitative Break-Even Point หักต้นทุนความเสียดทานจริงครบทั้ง 6 Tasks:
     - **ค่าคอมมิชชั่นโบรกเกอร์:** $0.157\% + \text{VAT } 7\% = 0.168\%$ ต่อขา (ไป-กลับ $0.336\%$)
     - **Bid-Ask Slippage:** หัก $1\text{ Tick}$ ทุกออร์เดอร์ ($0.50$ บ. บน ADVANC, $1.00$ บ. บน KBANK)
     - **Max Drawdown (MDD %):** ติดตามค่าการย่อตัวสูงสุดของ Equity Curve อย่างเข้มงวด
     - **Paper Trading Module ([`paper_trading/`](paper_trading/)):** บันทึกคำสั่งและ Audit Trail รายวันลงใน [`paper_trading_ledger.csv`](paper_trading/logs/paper_trading_ledger.csv)

---

## 📚 6. เอกสารอ้างอิงและคู่มือประกอบการสัมมนา
* [CN340_PROJECT_REPORT.md](CN340_PROJECT_REPORT.md): รายงานสรุปเชิงทฤษฎีและการประยุกต์ใช้ตามเกณฑ์ CN340
* [ADVISOR_DEFENSE_AND_AUDIT_GUIDE.md](ADVISOR_DEFENSE_AND_AUDIT_GUIDE.md): คู่มือตอบข้อซักถามและแนวทางป้องกันคำถามเชิงลึกจากคณะกรรมการ
* [paper_trading/README.md](paper_trading/README.md): คู่มือการปฏิบัติการ Paper Trading ชาเลนจ์ 1 เดือน
* [Update_SUMMARY.md](Update_SUMMARY.md): ประวัติและรายละเอียดการอัปเดตสถาปัตยกรรม Walk-Forward Validation
