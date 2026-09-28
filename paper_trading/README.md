# 📈 Institutional Paper Trading Harness (1-Month Live Trial)
> **ระบบจำลองการเทรดหุ้นอัตโนมัติเสมือนจริง (Paper Trading Module)**  
> โครงการวิชา CN340 Machine Learning — ภาควิชาวิศวกรรมคอมพิวเตอร์ มหาวิทยาลัยธรรมศาสตร์  
> **ระยะเวลาจำลอง:** 28 กันยายน – 28 ตุลาคม (1 เดือนเต็มตามข้อกำหนดของอาจารย์ที่ปรึกษา)

---

## 🎯 1. วัตถุประสงค์และหลักการ (Purpose & Financial Reality)

ระบบ Paper Trading นี้ถูกพัฒนาขึ้นเพื่อตอบข้อสงสัยและข้อกำหนดของอาจารย์ที่ปรึกษาในการประชุม:
1. **พิสูจน์ผลลัพธ์บน Live Market จริง:** ทดสอบโมเดลทำนายข้ามวัน (Next-Day / T+1 Ahead Models) บนข้อมูลตลาดหุ้นไทยปัจจุบัน (ADVANC & KBANK)
   * **การซิงโครไนซ์กรอบเวลา (Signal & Settlement Alignment):** สัญญาณเปิด Order คำนวณจากโมเดล Next-Day (`task1_next_day_price` และ `task2_next_day_direction`) ทำนายอัตราผลตอบแทนและทิศทางจากราคาปิดวันนี้สู่ราคาปิดวันพรุ่งนี้ ($Close_t \to Close_{t+1}$) ซึ่งตรงกับช่วงเวลาที่ Order เข้าและ Settle พอดี 100%
   * **Inference-Safe Feature Extraction:** แยกฟังก์ชันสกัด Features สำหรับ Inference โดยเฉพาะ ไม่ผูก Target ในอนาคต ทำให้ไม่เสียแถววันล่าสุดไป
2. **คิดต้นทุนความเสียดทานจริง (Transaction Friction 100%):**
   * **ค่าคอมมิชชั่นโบรกเกอร์:** $0.157\% + \text{VAT } 7\% = 0.168\%$ ต่อขา (ไป-กลับ $0.336\%$)
   * **Bid-Ask Spread Slippage:** หัก $1\text{ Tick}$ ทุกครั้งที่เกิด Order ($0.50$ บาทสำหรับ ADVANC, $1.00$ บาทสำหรับ KBANK) คิดเป็นต้นทุนไป-กลับรวมประมาณ $0.62\%$ (ADVANC) และ $0.74\%$ (KBANK)
3. **ระบบกรองสัญญาณรบกวน (Dynamic Hurdle Gate):**
   * ไม่ออก Order ทุกวันแบบสุ่มสี่สุ่มห้า เพื่อป้องกันปรากฏการณ์ "Broker Churn" (เทรดบ่อยจนค่าคอมฯ กินทุนหมด)
   * **Hurdle ต้องมากกว่าต้นทุนเสียดทานจริงเสมอ:** ตั้ง Hurdle ขั้นต่ำเริ่มต้นที่ $0.80\%$ (สูงกว่าต้นทุนไป-กลับ $0.62\text{-}0.74\%$) เพื่อให้มี Expected Net Return เป็นบวก
4. **ความสมจริงของตลาดหุ้นไทย (Long-Only Reality):**
   * ตลาดหุ้นไทย (SET) บัญชีเงินสดรายย่อยทั่วไปไม่สามารถ Short Sell หุ้นเปล่าได้ ระบบจึงรันในโหมด **Long-Only** เป็นหลัก (หากสัญญาณลงจะถือเงินสด 100% หรือขายเพื่อปิด Long เท่านั้น ไม่เปิด Short)
   * หากต้องการทดสอบ Short Sell สำหรับสถาบันที่มีพอร์ตยืมหุ้น (SBL) หรือ Single Stock Futures สามารถใส่แฟล็ก `--allow-short`
5. **⚠️ Log-Now, Settle-Later (ห้ามคำนวณ PnL จากคำทำนายตัวเองเด็ดขาด):**
   * ทุก Order ที่เปิด (`OPEN`) จะยังไม่มีการคำนวณกำไร/ขาดทุนใดๆ ทั้งสิ้น — บันทึกไว้เป็น *Pending* ใน `logs/pending_trades.json` เท่านั้น
   * PnL จะถูกคำนวณ ("Settle") ในการรันครั้งถัดไป **เมื่อมีราคาปิดจริงของวันถัดไปเข้ามาเท่านั้น** โดยเทียบ Entry Price (ราคาปิดวันที่เปิด Order) กับ Exit Price (ราคาปิดจริงที่รอบถัดมา)
   * หากรันตอนตลาดยังเปิดทำการ (10:00 - 16:40 น. ICT) ระบบจะขึ้นคำเตือนชัดเจนว่าแท่งราคาล่าสุดเป็นราคา Intraday ยังไม่ใช่ราคาปิดสมบูรณ์ (ATC)
   * สามารถสั่งล้าง Log เริ่มต้นใหม่ได้ทุกเมื่อด้วยคำสั่ง `python3 paper_trading/paper_trader.py --reset`

---

## ⚙️ 2. โครงสร้างไฟล์ในโฟลเดอร์ `paper_trading/`

```bash
paper_trading/
├── paper_trader.py            # สคริปต์หลักรัน Engine ประมวลผลและตัดสินใจ Order รายวัน (Log-Now, Settle-Later)
├── README.md                  # เอกสารคู่มือการใช้งานและหลักการคำนวณฉบับนี้
└── logs/
    ├── paper_trading_ledger.csv   # สมุดบันทึกธุรกรรมรายวัน (Transaction Ledger) — 1 แถวต่อ Event (OPEN/SETTLE/HOLD)
    ├── predictions_next_day.csv   # (หลัก) คำทำนาย Next-Day ของ Task 1-3 พร้อมผลจริง/ถูกผิด (PENDING -> RESOLVED เมื่อมีราคาปิดวันถัดไป)
    ├── predictions_same_day.csv   # (รอง) คำทำนาย Same-Day ของ Task 1-3 พร้อมผลจริง/ถูกผิด
    │                              #   ทั้งสองไฟล์เก็บทุกครั้งที่รัน ไม่ทับกัน, Price_Status บอกว่าใช้ราคา INTRADAY หรือ CLOSE
    ├── pending_trades.json        # Order ที่เปิดแล้วแต่ยังไม่ Settle (รอราคาปิดจริงของวันถัดไป) ต่อ Ticker
    └── portfolio_state.json       # ไฟล์บันทึกสถานะพอร์ตโฟลิโอ (Equity, Cash, MDD) — อัปเดตเฉพาะตอน Settle เท่านั้น
```

---

## 🚀 3. คำสั่งการใช้งาน (How to Run)

### 3.1 ล้างประวัติเพื่อเตรียมเริ่มเทรดใหม่ (Reset Ledger)
```bash
python3 paper_trading/paper_trader.py --reset
```

### 3.2 รันจำลองประจำวัน (Simulate Mode - ใช้ข้อมูลล่าสุดในระบบ)
```bash
python3 paper_trading/paper_trader.py --ticker ALL --mode simulate
```

### 3.3 รันดึงข้อมูลสดจากตลาดจริงผ่าน Yahoo Finance (Live Mode)
```bash
# ควรเปิดรันหลัง 16:45 น. เพื่อให้ได้ราคาปิดจริง ATC ครบถ้วน
python3 paper_trading/paper_trader.py --ticker ALL --mode live
```

### 3.4 เลือกรันเฉพาะหุ้นรายตัว และปรับค่า Hurdle
```bash
# เทรดเฉพาะ ADVANC โดยตั้ง Hurdle การเคลื่อนที่ขั้นต่ำ 0.8%
python3 paper_trading/paper_trader.py --ticker ADVANC --hurdle 0.8 --mode live

# เทรดเฉพาะ KBANK เงินทุนเริ่มต้น 2,000,000 บาท
python3 paper_trading/paper_trader.py --ticker KBANK --capital 2000000 --mode simulate
```

---

## 📊 4. โครงสร้างข้อมูลในสมุดบัญชี (`paper_trading_ledger.csv`)

ทุกครั้งที่รันระบบ ข้อมูลจะถูกบันทึกต่อท้าย (Append) ลงใน [`paper_trading/logs/paper_trading_ledger.csv`](file:///Users/timemy/Desktop/CN340/Stock%20trading/paper_trading/logs/paper_trading_ledger.csv) โดย 1 การรันอาจสร้างได้สูงสุด 2 แถว: แถว `SETTLE` (ถ้ามี Order ค้างจากรอบก่อนที่ถึงเวลา Settle) และแถว `OPEN`/`HOLD` (ผลการตัดสินใจของวันนี้) คอลัมน์สำคัญ:

| ชื่อคอลัมน์ | คำอธิบาย |
| :--- | :--- |
| `Timestamp` | เวลาที่ระบบประมวลผลคำสั่ง |
| `Event` | ประเภทเหตุการณ์: `OPEN` (เปิด Order ใหม่ ยังไม่มี PnL), `SETTLE` (ปิด Order เก่าด้วยราคาจริง มี PnL แล้ว), `HOLD` (ข้ามวันนั้น) |
| `Ticker` | สัญลักษณ์หุ้น (`ADVANC` หรือ `KBANK`) |
| `Opened_Date` / `Settled_Date` | วันที่เปิด Order / วันที่ Settle ด้วยราคาจริง (ว่างถ้ายังไม่เกิดเหตุการณ์นั้น) |
| `Action` | คำสั่งที่ระบบตัดสินใจ: `BUY / LONG`, `SELL / SHORT`, หรือ `HOLD` |
| `Entry_Price` / `Exit_Price` | ราคาปิดตอนเปิด Order / ราคาปิดจริงตอน Settle |
| `Predicted_Return_%` | ผลตอบแทนที่โมเดลคาดการณ์ตอนเปิด Order ($\hat{\Delta P}\%$) |
| `Actual_Return_%` | ผลตอบแทนจริงที่เกิดขึ้น คำนวณจาก Entry/Exit Price จริงเท่านั้น (มีค่าเฉพาะแถว `SETTLE`) |
| `Units` | จำนวนหุ้นที่ส่ง Order (คำนวณตาม Position Sizing) |
| `Gross_PnL_THB` | กำไร-ขาดทุนเบื้องต้นก่อนหักค่าธรรมเนียม (บาท) — มีค่าเฉพาะแถว `SETTLE` |
| `Friction_Fees_THB` | ค่าธรรมเนียมคอมมิชชั่น + Slippage ที่จ่ายให้โบรกเกอร์ (บาท) |
| `Net_PnL_THB` | กำไร-ขาดทุนสุทธิหลังหักค่าธรรมเนียมทั้งหมด (บาท) — มีค่าเฉพาะแถว `SETTLE` |
| `Portfolio_Value_THB` | มูลค่าสุทธิของพอร์ตโฟลิโอรวม (Equity Curve) ณ ตอนนั้น |
| `Max_Drawdown_%` | ค่าการย่อตัวสูงสุดจากจุดสูงสุดของพอร์ต (**Running MDD %**) |
| `Decision_Reason` | เหตุผลเชิงวิศวกรรมที่ระบบเลือกเทรดหรือข้าม (Noise Filter Status) |

---

## 🛡️ 5. สรุปตัวชี้วัดความเสี่ยง (Risk Metrics Formula)

1. **Cumulative Net Equity:**
   $$\text{Equity}_t = \text{Equity}_{t-1} + \text{Net PnL}_t$$
2. **High-Water Mark (HWM):**
   $$\text{HWM}_t = \max(\text{HWM}_{t-1}, \text{Equity}_t)$$
3. **Max Drawdown (MDD %):**
   $$\text{Drawdown}_t = \frac{\text{Equity}_t - \text{HWM}_t}{\text{HWM}_t} \times 100\%$$
   $$\text{MDD} = \min_{t}(\text{Drawdown}_t)$$
4. **Total Friction per Round-Trip:**
   $$\text{Friction}\% = (0.157\% \times 1.07 \times 2) + \left(\frac{\text{Tick Size}}{\bar{P}} \times 100\right)$$
