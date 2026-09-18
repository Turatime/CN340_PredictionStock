# 📈 Institutional Paper Trading Harness (1-Month Live Trial)
> **ระบบจำลองการเทรดหุ้นอัตโนมัติเสมือนจริง (Paper Trading Module)**  
> โครงการวิชา CN340 Machine Learning — ภาควิชาวิศวกรรมคอมพิวเตอร์ มหาวิทยาลัยธรรมศาสตร์  
> **ระยะเวลาจำลอง:** 28 กันยายน – 28 ตุลาคม (1 เดือนเต็มตามข้อกำหนดของอาจารย์ที่ปรึกษา)

---

## 🎯 1. วัตถุประสงค์และหลักการ (Purpose & Financial Reality)

ระบบ Paper Trading นี้ถูกพัฒนาขึ้นเพื่อตอบข้อสงสัยและข้อกำหนดของอาจารย์ที่ปรึกษาในการประชุม:
1. **พิสูจน์ผลลัพธ์บน Live Market จริง:** ทดสอบโมเดลที่ผ่านการเทรนด้วย 3-Fold Walk-Forward Validation บนข้อมูลตลาดหุ้นไทยปัจจุบัน (ADVANC & KBANK)
2. **คิดต้นทุนความเสียดทานจริง (Transaction Friction 100%):**
   * **ค่าคอมมิชชั่นโบรกเกอร์:** $0.157\% + \text{VAT } 7\% = 0.168\%$ ต่อขา (ไป-กลับ $0.336\%$)
   * **Bid-Ask Spread Slippage:** หัก $1\text{ Tick}$ ทุกครั้งที่เกิด Order ($0.50$ บาทสำหรับ ADVANC, $1.00$ บาทสำหรับ KBANK)
3. **ระบบกรองสัญญาณรบกวน (Selective Hurdle Gate):**
   * ไม่ออก Order ทุกวันแบบสุ่มสี่สุ่มห้า เพื่อป้องกันปรากฏการณ์ "Broker Churn" (เทรดบ่อยจนค่าคอมฯ กินทุนหมด)
   * เข้าเทรดเฉพาะเมื่อ $\left|\hat{\Delta P}\%\right| \ge \text{Hurdle } (0.50\%)$ และโมเดลทำนายทิศทางมีความมั่นใจ $\ge 55\%$
4. **⚠️ Log-Now, Settle-Later (ห้ามคำนวณ PnL จากคำทำนายตัวเองเด็ดขาด):**
   * ทุก Order ที่เปิด (`OPEN`) จะยังไม่มีการคำนวณกำไร/ขาดทุนใดๆ ทั้งสิ้น — บันทึกไว้เป็น *Pending* ใน `logs/pending_trades.json` เท่านั้น
   * PnL จะถูกคำนวณ ("Settle") ในการรันครั้งถัดไป **เมื่อมีราคาปิดจริงของวันถัดไปเข้ามาเท่านั้น** โดยเทียบ Entry Price (ราคาปิดวันที่เปิด Order) กับ Exit Price (ราคาปิดจริงที่รอบถัดมา) — ไม่ใช่เอาค่าที่โมเดลทำนายมาคิดเป็นกำไรทันที เพราะจะทำให้ทุก Order ดูเหมือน "ชนะ" เสมอโดยไม่มีความหมายใดๆ ในเชิงพิสูจน์ผลจริง
   * ต้องรันสคริปต์นี้ **อย่างน้อยวันละ 1 ครั้ง (ทุกวันทำการ ต่อเนื่อง)** เพื่อให้ Order ที่เปิดค้างไว้ถูก Settle ด้วยราคาจริงในวันถัดไปเสมอ ถ้าข้ามวันไปหลายวันจะยัง Settle ให้อัตโนมัติในรอบถัดไปที่รัน (เทียบกับแท่งราคาล่าสุดที่ดึงมาได้)

---

## ⚙️ 2. โครงสร้างไฟล์ในโฟลเดอร์ `paper_trading/`

```bash
paper_trading/
├── paper_trader.py            # สคริปต์หลักรัน Engine ประมวลผลและตัดสินใจ Order รายวัน (Log-Now, Settle-Later)
├── README.md                  # เอกสารคู่มือการใช้งานและหลักการคำนวณฉบับนี้
└── logs/
    ├── paper_trading_ledger.csv   # สมุดบันทึกธุรกรรมรายวัน (Transaction Ledger) — 1 แถวต่อ Event (OPEN/SETTLE/HOLD)
    ├── pending_trades.json        # Order ที่เปิดแล้วแต่ยังไม่ Settle (รอราคาปิดจริงของวันถัดไป) ต่อ Ticker
    └── portfolio_state.json       # ไฟล์บันทึกสถานะพอร์ตโฟลิโอ (Equity, Cash, MDD) — อัปเดตเฉพาะตอน Settle เท่านั้น
```

---

## 🚀 3. คำสั่งการใช้งาน (How to Run)

### 3.1 รันจำลองประจำวัน (Simulate Mode - ใช้ข้อมูลล่าสุดในระบบ)
```bash
python3 paper_trading/paper_trader.py --ticker ALL --mode simulate
```

### 3.2 รันดึงข้อมูลสดจากตลาดจริงผ่าน Yahoo Finance (Live Mode)
```bash
python3 paper_trading/paper_trader.py --ticker ALL --mode live
```

### 3.3 เลือกรันเฉพาะหุ้นรายตัว และปรับค่า Hurdle
```bash
# เทรดเฉพาะ ADVANC โดยตั้ง Hurdle การเคลื่อนที่ขั้นต่ำ 0.6%
python3 paper_trading/paper_trader.py --ticker ADVANC --hurdle 0.6 --mode live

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
