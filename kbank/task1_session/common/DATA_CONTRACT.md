# ข้อกำหนดข้อมูลกลาง — ฉบับรอตรวจทาน

## ขอบเขตและแหล่งข้อมูล

- ใช้ `data/KBANK_1m.csv` และ `data/KBANK_5m.csv` เท่านั้น ไม่เปลี่ยนไปใช้ 1h
- ทำนายราคาปิดเช้าและบ่ายของวันเป้าหมาย ไม่ใช่ราคาอีก 15 นาที
- ทุกเวลาใช้ `Asia/Bangkok` และบันทึก ISO 8601 ที่มี `+07:00`
- แหล่งตามโค้ด: TradingView public chart websocket, `SET:KBANK`, session `regular`, adjustment `splits`
  (`scripts/fetch_intraday.py:63`, `:82–85`, `:107`)
- Timestamp แบบเริ่มแท่งเป็นสมมติฐานที่มีหลักฐานสนับสนุนจาก `data/README.md:12`
  และการรวม 1m → 5m ที่ตรงกัน แต่ยังไม่มีสัญญาข้อมูลของ websocket ยืนยันฟิลด์นั้นโดยตรง
- CSV ไม่มี `received_at`, `bar_finalized_at` หรือประเภท auction จึงยืนยัน historical availability
  ณ deadline หรือราคาปิดทางการจาก CSV อย่างเดียวไม่ได้
- การดึงใหม่อาจแทนค่าบาร์เก่า (`scripts/fetch_intraday.py:119–123`); จึงล็อก SHA-256 ของ snapshot
  และยังต้องยืนยันเรื่อง split-adjustment เทียบราคาบาทจริง/ข้อมูลที่มีในเวลานั้น

## หน่วยตัวอย่างและคีย์

หนึ่งตัวอย่าง = `(target_date, round, interval)`; ทั้ง ANN และ CNN ใช้คีย์เดียวกัน
หลายหน้าต่างหรือหลาย representation ไม่ใช่ target อิสระเพิ่ม
`target_date` เป็นวันที่ที่ต้องการราคาปิด ไม่ใช่วันที่เริ่มหน้าต่างย้อนหลัง

| Field | ความหมาย |
|---|---|
| `target_date` | วันเป้าหมายตาม Asia/Bangkok |
| `round` | `morning` หรือ `afternoon` |
| `prediction_deadline` | เช้า D 09:30 หรือบ่าย D 13:00; ต้องออกคำทำนาย **ก่อน** เวลานี้ |
| `previous_observed_trading_date` | วันที่มีข้อมูลก่อน D ในไฟล์ความถี่นั้น; เป็นวันอ้างอิงชั่วคราว ไม่ใช่ปฏิทินทางการที่ยืนยันแล้ว |
| `input_blocks` | เช้าใช้ P; บ่ายใช้ P และ M |
| `base_price` | เช้า: close ท้ายวันก่อนจาก feed; บ่าย: close เช้าวัน D จาก feed |
| `target_price` | เช้า: morning feed proxy; บ่าย: ยังไม่กำหนด ค่าเลือกต้องว่างจนผู้ใช้ตกลง |
| `source` / source line | CSV snapshot ที่มี hash และเลขบรรทัดรวม header เริ่มแถวข้อมูลแรกที่ 2 |
| `local_data_eligible` | ผ่านกฎคุณภาพของความถี่นั้นและรอบนั้น |
| `data_eligible` | ผ่านกฎของ protocol; common_dates ต้องผ่านทั้งสองความถี่ |
| `target_verified` | `False` ใน snapshot นี้ ไม่มีแหล่งราคาทางการอิสระยืนยัน |

ราคาผู้สมัครเก็บในตาราง labels ไม่ใช่ metadata input กลาง:
`morning_target_price`, `continuous_candidate_price`, `feed_day_end_candidate_price`
พร้อม timestamp และ source line ของแต่ละค่า โดย `selected_afternoon_target` ยังว่างทั้งหมด
ชื่อ `target_price` จึงเป็น logical field ของสัญญาข้อมูล ยังไม่มีคอลัมน์บ่ายที่เลือกค่าให้เงียบ ๆ

## ขอบเขตบล็อก P/M

ให้ timestamp เป็น `t_start`, ความยาวแท่งเป็น Δ=1 หรือ 5 นาที
แท่งมีสิทธิ์เข้า window `[start,end)` ก็ต่อเมื่อ
`t_start >= start` และ `t_start + Δ <= end` เท่านั้น
ห้ามใช้เพียง `t_start < end` หากแท่งจะจบเกินขอบ

| บล็อก | วันอ้างอิง | ช่วง | 1m ที่คาดหวัง | 5m ที่คาดหวัง |
|---|---|---|---:|---:|
| P | วันซื้อขายก่อน D | `[15:30,16:30)` | 60: 15:30 ถึง 16:29 | 12: 15:30 ถึง 16:25 |
| M | D | `[11:30,12:30)` | 60: 11:30 ถึง 12:29 | 12: 11:30 ถึง 12:25 |

แท่งเริ่ม 16:30 ไม่อยู่ใน P; แท่งเริ่ม 12:30 ไม่อยู่ใน M
P ใช้เฉพาะช่วงต่อเนื่อง แม้ base เช้าอาจเป็นราคาท้ายวันก่อนหลังช่วงประมูล
M ของวัน D ไม่เป็น input ของรอบเช้า; การตรวจ M ในตารางเป็นการ audit ไม่อนุญาตใช้เป็นฟีเจอร์เช้า
รูปแบบ ANN/CNN อาจต่างกัน แต่ต้องใช้บาร์ที่มีสิทธิ์ชุดเดียวกันภายใต้ window นี้
การยืนยัน CNN ภาพหรือ 1D CNN ยังเปิดอยู่ ไม่กำหนดจำนวน channels หรือขนาดภาพในสัญญากลาง

นอกจาก bar end <= window end และ window end < deadline แล้ว การใช้จริงต้องมี
`received_at < prediction_time < deadline` และทราบว่าบาร์สมบูรณ์แล้ว
ขณะนี้ตรวจได้เพียงเวลาตลาดตาม timestamp; ไม่อ้างว่าตรวจ network/feed latency แล้ว

## Target เช้า และราคาฐานวันก่อน

เช้า: เลือก close ล่าสุดของแท่งในวัน D ที่เริ่มตั้งแต่ 09:55 และสิ้นสุดไม่เกิน 12:30
ต้องพบ endpoint 12:29 สำหรับ 1m หรือ 12:25 สำหรับ 5m จึงผ่านกฎ endpoint แบบเข้ม
นี่คือค่าตัวแทนราคาสุดท้ายรอบเช้าของ feed ไม่ใช่ราคาที่ตรวจยืนยันกับแหล่งทางการแล้ว
ช่องว่างก่อน endpoint ไม่ถูกเติม; ถ้าอยู่ใน M จะตัดบ่าย แต่ไม่ตัดเช้าเพียงเพราะ input M มีช่องว่าง
เพราะ M ไม่ใช่ input เช้า ทั้งนี้ความน่าเชื่อถือของ label proxy ยังต้องตรวจภายนอก

base เช้า: close ของแท่งสุดท้ายในวันอ้างอิงก่อนหน้า ต้องมี timestamp ใน `[16:35,16:40)`
ตามรูปแบบ feed snapshot นี้ เพื่อยืนยันเพียงว่ามี endpoint ช่วงท้ายวัน
เกณฑ์นี้ไม่พิสูจน์ว่ารวม auction หรือเป็นราคาปิดทางการ
ต้องคงราคาและ timestamp ของแต่ละความถี่ไว้แยกกัน ห้ามเลือกค่าข้ามความถี่เมื่อขัดกัน

ตรวจ cross-frequency ด้วย tolerance absolute `1e-9`, relative `0`
ทั้ง target เช้าวัน D และ base เช้าวันก่อนหน้า หากไม่เท่าหรือขาดค่าให้ flag และตัดการเทียบตรง
วันที่ก่อนหน้าที่มีเพียง 5m ห้ามยืมมาเติม base/P ของ 1m โดยไม่ประกาศเป็นการทดลองผสมใหม่

## ผู้สมัคร target บ่าย — ยังไม่เลือก

1. `continuous_candidate_price`: close ล่าสุดของแท่งช่วงบ่ายที่เริ่มตั้งแต่ 13:55
   และสิ้นสุดไม่เกิน 16:30; ต้องมี endpoint 16:29 / 16:25
2. `feed_day_end_candidate_price`: close ของแท่งสุดท้ายในวันนั้น
   ต้องมี timestamp ใน `[16:35,16:40)` ตามรูปแบบ feed ปัจจุบัน

แสดงสองค่าคู่กันใน labels โดยไม่สร้าง target บ่ายค่าเดียว ไม่ใช้ขนาดความต่างของสองราคา
เลือกนิยามหรือขยับขอบ split และยังไม่ถือค่าที่สองเป็นราคาปิดทางการ
แถวบ่ายต้องมีผู้สมัครทั้งสอง endpoint ครบเพื่อ audit ได้ แต่ `builder_ready=False` จนตกลงนิยาม
ไม่มีการนำราคาบ่ายวัน D เข้า input รอบบ่าย

ประเด็นอ้างอิงภายนอกสำหรับตรวจต่อ: SET แยก continuous trading สิ้นสุด 16:30 ออกจาก closing auction
ที่สุ่มจบ 16:35–16:40:
https://www.set.or.th/en/market/information/trading-procedure/opening-closing-price-calculation
ควรยืนยันแหล่ง daily official close และกรณีไม่มี auction/หยุดซื้อขายก่อนยก proxy เป็น official label

## กฎคุณภาพเบื้องต้น

ใช้ **strict-grid review policy**: ไม่เติมแท่ง ไม่อนุมานว่าช่องว่างคือไม่มี trade
เป็นข้อเสนอแบบอนุรักษนิยมสำหรับตรวจข้อมูล ไม่ใช่ข้อเท็จจริงว่า feed เสียทุกช่องที่หาย

- P ต้องครบกริดทุกกรณี; M ต้องครบเฉพาะบ่าย; เช้ายังต้องมี morning target endpoint
- P ไม่มีวันก่อนหน้า: `PREVIOUS_DATE_UNAVAILABLE`
- บล็อกมี timestamp หาย/นอกกริด: `MISSING_OR_OFFGRID_BAR` พร้อมรายการ timestamp
- endpoint ราคาฐาน/target ไม่ครบ: flag ที่ระบุ endpoint และไม่รับแถวนั้น
- cross-frequency ขัดกัน: flag conflict และไม่เลือกค่าแทน
- ไม่กรองด้วยทิศทางราคา ขนาดผลตอบแทน ความยากของ test หรือคะแนนโมเดล
- ทุกแถวมี warning ว่า timestamp, official calendar, arrival time และ official close ยังไม่ยืนยัน
- มีเพียงวันที่ปรากฏในไฟล์เป็น candidate; วันธรรมดาที่หายทั้งวันไม่ได้ถูกวินิจฉัยว่าเป็นวันหยุดเอง
  ต้อง join ปฏิทิน SET/ประกาศหยุดซื้อขายก่อน builder; คำว่า previous trading date จึงยัง provisional

## Split และการแยก test

ใช้ขอบวันเดียวกันทุก protocol และทุก round เพื่อไม่ให้ label เป็น train ใน protocol หนึ่งแต่เป็น test อีก protocol
Train: วันที่ก่อน 12 ต.ค. 2026; validation: `[12 ต.ค.,21 ต.ค.)`; test: ตั้งแต่ 21 ต.ค. ถึง snapshot 28 ต.ค.
ขอบนี้สืบจากแผนก่อนหน้า ไม่ขยับตามจำนวนที่ผ่านหรือพฤติกรรมราคาใน test
`split_manifest.csv` บันทึกวันจริงทุกวันและผลผ่าน/ไม่ผ่านหลังตรวจ

common_dates = intersection ของวันทั้งสองความถี่ และรับรอบนั้นเมื่อทั้งคู่ผ่าน
full_history_1m / full_history_5m = วันของความถี่นั้นเอง; ใช้เพื่อศึกษาประวัติทั้งหมด แยกรายงานจากการเทียบตรง
ไม่เลือก 5m เป็นตัวหลักจากจำนวนวันที่เหลือ และไม่นับ common กับ full_history เป็นตัวอย่างใหม่เพิ่ม
วันเดียวกันทั้งสองรอบมี split เดียวกัน แม้รอบหนึ่งอาจถูกตัดด้วยคุณภาพ

เก็บ labels ของ test แยกที่ `sealed_test/labels.csv`
และ base ของ test ที่ `sealed_test/inputs.csv` เพราะ base บ่ายสามารถเปิดเผย label เช้าได้
`review_rows.csv` จึงเว้น base_price ของ test ว่าง มีเพียง pointer และ metadata
ไม่ส่ง test labels เข้า feature selection, scaling fit, early stopping หรือการเลือกข้อกำหนด
ไม่มีการคำนวณ RMSE หรือผลโมเดลในงานนี้

การแยกเป็นการจัดไฟล์และวินัยการใช้งาน ไม่ใช่ encryption/สิทธิ์ปิดกั้นการอ่าน:
raw CSV ยังอยู่ใน repository และข้อมูลบางวันเคยถูกเปิด/ยกตัวอย่างในบทสนทนาก่อนหน้าแล้ว
จึงไม่อ้างว่า test นี้เป็น blind holdout ที่ไม่เคยเห็น; สำหรับข้อสรุปจริงควรมีข้อมูลนาทีวันใหม่ที่ยังไม่ใช้
