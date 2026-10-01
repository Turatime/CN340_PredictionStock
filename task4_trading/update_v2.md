สรุปการพัฒนา Task 4 Trading
1. วัตถุประสงค์
Task 4 มีหน้าที่นำผลพยากรณ์แบบ Out-of-Sample (OOS) จาก
- Task 1 --- การพยากรณ์ราคา/ผลตอบแทนวันถัดไป
- Task 2 --- การพยากรณ์ทิศทางวันถัดไป
มาแปลงเป็นสถานะการลงทุน (Position) และประเมินผลด้วย Backtest
Task 4 ไม่ใช่โมเดล Machine Learning ตัวใหม่ แต่เป็น Decision/Trading Layer
ที่ทำงานต่อจาก Task 1 และ Task 2
Backtest ปัจจุบันเป็นแบบ Idealized Backtest ซึ่งยังไม่รวม:
- Commission
- Spread
- Slippage
จุดประสงค์หลักคือใช้เปรียบเทียบคุณภาพของ Trading Signal
ไม่ใช่ใช้เป็นประมาณการผลตอบแทนจริงจากการซื้อขาย
2. ข้อมูลที่ใช้
Task 4 อ่านข้อมูล OOS จาก:
task1_next_day_price/backtest/
├── oos_predictions_ADVANC.csv
└── oos_predictions_KBANK.csv

task2_next_day_direction/backtest/
├── oos_predictions_ADVANC.csv
└── oos_predictions_KBANK.csv
หุ้นแต่ละตัวมีข้อมูล 649 แถว ช่วง:
2024-01-03 -> 2026-08-27
จำนวนข้อมูลแต่ละ Fold:
Fold 1 = 243 แถว
Fold 2 = 242 แถว
Fold 3 = 164 แถว
ข้อมูล Task 1 และ Task 2 ถูก Merge ด้วย Date และมีการตรวจสอบว่า Fold
ของทั้งสอง Task ตรงกัน
3. โครงสร้างไฟล์ Task 4
task4_trading/
├── run.py
├── strategies.py
├── backtest.py
├── metrics.py
└── results/
หน้าที่แต่ละไฟล์:
- strategies.py --- กำหนดกฎการสร้าง Position
- backtest.py --- นำ Position ไปคำนวณกับผลตอบแทนจริงและสร้าง Equity
  Curve
- metrics.py --- คำนวณตัวชี้วัดผลการลงทุน
- run.py --- ควบคุมการโหลดข้อมูล, Validation, เลือก Strategy, Final Test
  และบันทึกผล
4. Strategy ที่ใช้
ปรับให้ตรงกับแนวทางของ ploy-v2 โดยมี Candidate Strategy หลัก 4 แบบ
4.1 Task 1 Continuous
นำ Predicted Return จาก Task 1 มาแปลงเป็น Position แบบต่อเนื่อง
cap = Percentile 90 ของ |Pred_Return| จากข้อมูล Validation

position = clip(Pred_Return / cap, -1, +1)
ความหมายของ Position:
-1.0 = Short เต็ม Position
 0.0 = ไม่ถือสถานะ
+1.0 = Long เต็ม Position
หากสัญญาณมีขนาดเล็ก Position ก็จะเล็กลงตามสัดส่วน
4.2 Task 1 Hurdle
เปิดสถานะเต็มเมื่อขนาดของ Predicted Return ผ่านค่า Hurdle
ถ้า |Pred_Return| >= hurdle:
    position = sign(Pred_Return)
ถ้าไม่ถึง:
    position = 0
ค่า Hurdle ที่ทดลอง:
0.00 × cap
0.25 × cap
0.50 × cap
0.75 × cap
4.3 Task 2 Continuous
นำความน่าจะเป็นขาขึ้นจาก Task 2 มาแปลงเป็น Position:
position = (Prob_Up - 0.5) × 2
ตัวอย่าง:
Prob_Up = 0.50 ->  0.00
Prob_Up = 0.60 -> +0.20
Prob_Up = 0.80 -> +0.60

Prob_Up = 0.40 -> -0.20
Prob_Up = 0.20 -> -0.60
4.4 Task 2 Hurdle
คำนวณ Signal ก่อน:
signal = (Prob_Up - 0.5) × 2
จากนั้น:
ถ้า |signal| >= hurdle:
    position = sign(signal)
ถ้าไม่ถึง:
    position = 0
Task 2 ใช้ cap = 1.0
ค่า Hurdle Fraction:
0.00
0.25
0.50
0.75
Candidate แบบ Hurdle ต้องมี Active Trading Days อย่างน้อย 20 วัน
5. การแบ่ง Validation และ Final Test
เพื่อไม่ให้เลือก Strategy จากข้อมูล Final Test โดยตรง แบ่งข้อมูลเป็น:
Fold 1 + Fold 2
        ↓
Validation / เลือก Strategy
        ↓
เลือก Candidate ที่ Validation Sharpe สูงสุด
        ↓
ล็อก Strategy + Cap + Hurdle
        ↓
Fold 3
        ↓
Final Test
Validation
ใช้ Fold 1--2:
243 + 242 = 485 แถว
เปรียบเทียบ:
Task1 Continuous
Task1 Hurdle
Task2 Continuous
Task2 Hurdle
จากนั้นเลือก Candidate ที่มี Validation Sharpe Ratio สูงสุด
Final Test
ใช้เฉพาะ:
Fold 3 = 164 แถว
นำ Strategy, Cap และ Hurdle ที่เลือกจาก Validation มาใช้โดยตรง
ไม่มีการคำนวณ Cap/Hurdle ใหม่จาก Fold 3 และไม่ย้อนกลับไปปรับค่าหลังเห็นผล Final
Test
6. จุดสำคัญที่แก้ไขระหว่างพัฒนา
6.1 แก้ Backtest จาก Long/Cash เป็น Long/Short
Backtest รุ่นแรกกำหนด Position เป็น:
0 ถึง +1
และมี:
Position.clip(0.0, 1.0)
ทำให้ Short Position ที่เป็นค่าติดลบถูกเปลี่ยนเป็น 0
แต่ Strategy ของ ploy-v2 ใช้ช่วง:
-1 ถึง +1
จึงแก้เป็น:
Position.clip(-1.0, 1.0)
หลังแก้แล้ว Backtest รองรับทั้ง Long และ Short
6.2 แก้การนับ Active Days และ Win Rate
เดิมใช้:
Position > 0
ซึ่งนับเฉพาะ Long
แก้เป็น:
Position != 0
เพื่อให้นับทั้ง Long และ Short
6.3 แก้ Maximum Drawdown
เพิ่ม Initial Capital เป็นจุดเริ่มต้นของ Equity Curve ก่อนคำนวณ Maximum Drawdown
เพื่อให้กรณีขาดทุนตั้งแต่ Trade แรกถูกนับอย่างถูกต้อง
7. Winner จาก Validation
ADVANC
Strategy          : Task1 Hurdle (0.75 × cap)
Task1 cap         : 0.29%
Hurdle            : 0.2175%
Validation Sharpe : 1.4029
Validation Return : +29.7310%
Validation Trades : 111
ค่า Hurdle:
0.29 × 0.75 = 0.2175%
ดังนั้นจะเปิด Long หรือ Short เต็ม Position เมื่อ:
|Pred_Return_%| >= 0.2175%
KBANK
Strategy          : Task1 Continuous
Task1 cap         : 0.17%
Validation Sharpe : 0.5597
Validation Return : +8.3488%
Validation Trades : 466
สูตร Position:
position = clip(Pred_Return_% / 0.17, -1, +1)
8. ผล Final Test --- Fold 3
  หุ้น       Strategy          Total    Sharpe         Max    Active   Exposure*   Win Rate
           ที่ล็อกจาก          Return              Drawdown      Days
           Validation                                                           
  ADVANC   Task1 Hurdle   +7.7513%    1.1975    -5.7235%        33     20.1220%   45.4545%
           (0.75×cap)                                                           
  KBANK    Task1          +6.8774%    0.7079   -14.8458%       164    100.0000%   40.2439%
       Continuous                                                           
หมายเหตุ: Exposure_% ใน Metrics ปัจจุบันหมายถึง สัดส่วนจำนวนวันที่
Position ไม่เท่ากับ 0 ไม่ใช่ค่าเฉลี่ยเปอร์เซ็นต์เงินทุนที่นำไปลงทุน

9. ไฟล์ผลลัพธ์ที่สร้างขึ้น
task4_trading/results/
├── ADVANC_task4_input.csv
├── KBANK_task4_input.csv
├── task4_input_all.csv
│
├── ADVANC_strategy_validation.csv
├── KBANK_strategy_validation.csv
├── strategy_validation_all.csv
│
├── strategy_winners.csv
│
├── ADVANC_final_test_backtest.csv
├── KBANK_final_test_backtest.csv
└── final_test_results.csv
ไฟล์สำคัญ:
- strategy_validation_all.csv --- ผล Validation ของ Candidate
  Strategies
- strategy_winners.csv --- Strategy ที่เลือกจาก Fold 1--2
- final_test_results.csv --- ผล Final Test ของ Fold 3
- *_final_test_backtest.csv --- รายละเอียด Backtest รายวันของ Final
  Test
10. Checklist งานที่เสร็จแล้ว
- [x] โหลด OOS Predictions จาก Task 1
- [x] โหลด OOS Predictions จาก Task 2
- [x] Merge Task 1 และ Task 2 ด้วย Date
- [x] ตรวจสอบ Fold ให้ตรงกัน
- [x] ทำ Task 1 Continuous
- [x] ทำ Task 1 Hurdle
- [x] ทำ Task 2 Continuous
- [x] ทำ Task 2 Hurdle
- [x] รองรับ Long/Short Position ช่วง [-1, +1]
- [x] ทำ Idealized Backtest
- [x] คำนวณ Return
- [x] คำนวณ Sharpe Ratio
- [x] คำนวณ Maximum Drawdown
- [x] คำนวณ Active Days / Exposure / Win Rate
- [x] ใช้ Fold 1--2 สำหรับ Validation
- [x] กำหนด Hurdle Candidate ต้องมี Active Days อย่างน้อย 20 วัน
- [x] เลือก Strategy ด้วย Validation Sharpe
- [x] Freeze Strategy / Cap / Hurdle
- [x] ใช้ Fold 3 เป็น Final Test
- [x] บันทึก Validation Winners
- [x] บันทึก Final Test Results
- [x] แก้ Bug Long/Cash → Long/Short
- [x] แก้การนับ Short Position ใน Metrics
- [x] แก้ Maximum Drawdown ให้รวม Initial Capital
11. ส่วนที่ยังไม่ได้ทำ แต่เป็นงานเสริม
ส่วนต่อไปนี้ ไม่จำเป็นสำหรับ Core Task 4 ที่ทำเสร็จแล้ว แต่สามารถเพิ่มภายหลังได้:
- Buy & Hold Benchmark เฉพาะ Fold 3
- Long-only Comparison
- Commission
- VAT
- Bid/Ask Spread
- Slippage
- Net-of-Cost Backtest
- Equity Curve / กราฟสำหรับรายงาน
Task 4 ปัจจุบันจึงเป็น Idealized Long/Short Signal-Quality Backtest
ตามแนวทางหลักของ ploy-v2
12. Flow สุดท้าย
Task 1 OOS + Task 2 OOS
          ↓
Merge ด้วย Date
          ↓
ตรวจสอบ Fold
          ↓
Fold 1 + Fold 2
          ↓
VALIDATION
          ↓
Task1 Continuous
Task1 Hurdle
Task2 Continuous
Task2 Hurdle
          ↓
Hurdle Candidate ต้องมี
Active Days >= 20
          ↓
เลือก Validation Sharpe สูงสุด
          ↓
FREEZE
Strategy + Cap + Hurdle
          ↓
Fold 3
          ↓
FINAL TEST
          ↓
ADVANC
Task1 Hurdle 0.75×cap
Return = +7.7513%
Sharpe = 1.1975

KBANK
Task1 Continuous
Return = +6.8774%
Sharpe = 0.7079
ข้อสำคัญ: Fold 3 เป็น Final Test แล้ว จึงไม่ควรนำผล Fold 3 ไปปรับ
Strategy, Cap หรือ Hurdle แล้วย้อนกลับมาทดสอบใหม่