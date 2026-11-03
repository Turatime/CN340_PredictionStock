# ตรวจช่องว่าง input และข้อเสนอนโยบาย — ยังไม่ยืนยัน

สถานะ `PROPOSED_NOT_CONFIRMED`; อยู่บน branch `feat/kbank-task1-session`
ตรวจเฉพาะ **train/validation** ตาม split เดิม: train ก่อน 12 ต.ค. 2026,
validation 12/14/15/19/20 ต.ค.; ไม่ประเมินนโยบายบน test
ไม่เปิด `sealed_test/`, ไม่เปิดไฟล์ labels และไม่อ่านค่า OHLCV เพื่อเลือกกฎ
raw CSV อ่านเฉพาะ timestamp ก่อน 21 ต.ค. 2026 เพื่อหาตำแหน่งแท่ง
ไม่มีการฝึกโมเดล คำนวณคะแนน หรือเปลี่ยน split/ผล strict เดิม

## ไฟล์ในงานตรวจครั้งนี้

| ไฟล์ | สิ่งที่มี |
|---|---|
| `README.md` | ผลตรวจและสัญญานโยบาย input แบบเสนอ พร้อมข้อจำกัด |
| `policy_proposal.json` | กฎ A/B แบบอ่านด้วยโปรแกรมได้; builder_ready=False และ target บ่ายยังไม่เลือก |
| `block_gaps_train_validation.csv` | 184 บล็อก P/M: จำนวนและสัดส่วนที่หาย ช่วงยาวที่สุด ตำแหน่ง และผลกฎ input |
| `gap_runs_train_validation.csv` | 73 ช่วงขาดต่อเนื่อง: ขอบช่วง จำนวนช่อง ตำแหน่ง และแท่ง 5m ที่ครอบคลุมพร้อม source line |
| `gap_summary_train_validation.csv` | สรุปแยก 1m/5m และ P/M; ไม่รวมวันไม่มี reference เป็นแท่งหายที่สังเกตได้ |
| `policy_eligibility_train_validation.csv` | 428 แถว: protocol × วัน × รอบ × policy; ANN/CNN ใช้สถานะข้อมูลเดียวกัน พร้อมเหตุผลรับ/ตัด |
| `sample_counts_train_validation.csv` | 24 แถว: จำนวน candidate/ผ่าน/ไม่ผ่านแยก protocol, round, split, policy |
| `audit_manifest.json` | hashes ผลลัพธ์/strict เดิม และข้อยืนยันขอบเขตการตรวจ |
| `audit_development_gaps.py` | สคริปต์ audit timestamp และสร้างตารางเหล่านี้; ไม่ใช่ dataset builder และไม่มี model/feature generation |

เรียก audit ซ้ำจาก repo root ได้ด้วย
`python -B kbank/task1_session/common/gap_policy_review/audit_development_gaps.py`
สคริปต์เขียนเฉพาะตารางและ manifest ในโฟลเดอร์ใหม่นี้ ไม่เขียนผล strict ที่โฟลเดอร์แม่
ไม่เข้า directory `sealed_test/` และไม่อ่าน development labels

## ข้อเท็จจริงจาก train/validation

บล็อก P ใช้วันอ้างอิงก่อนหน้า `[15:30,16:30)` และ M ใช้วันเป้าหมาย `[11:30,12:30)`
แต่ละบล็อกคาดหวัง 60 ช่องของ 1m หรือ 12 ช่องของ 5m
แท่งต้องเริ่มใน window และสิ้นสุดไม่เกินขอบ end; ไม่มีการนับแท่งที่คร่อมขอบ
จำนวนบล็อกด้านล่างอิงวันเป้าหมายในไฟล์ความถี่นั้นเอง ไม่ได้ทำให้ 1m มีประวัติมากขึ้น

| ความถี่/บล็อก | Candidate blocks | ไม่มีวันอ้างอิง | บล็อกมีช่องว่าง* | ช่องหายรวม | สัดส่วนรวม* | หายต่อบล็อกสูงสุด | ช่วงหายต่อเนื่องยาวสุด |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1m P | 15 | 1 | 7/14 | 30 | 30/840 = 3.57% | 20/60 = 33.33% | 4 นาที |
| 1m M | 15 | 0 | 10/15 | 66 | 66/900 = 7.33% | 15/60 = 25% | 3 นาที |
| 5m P | 77 | 1 | 0/76 | 0 | 0% | 0% | 0 นาที |
| 5m M | 77 | 0 | 1/77 | 1 | 1/924 = 0.11% | 1/12 = 8.33% | 5 นาที |

\* ไม่นับบล็อกที่ไม่มีวันอ้างอิง: ไม่มี window ให้สังเกต จึงไม่เหมารวมว่าเป็น 60/12 แท่งที่หาย

| ความถี่/บล็อก | ช่องหายต้นบล็อก | ช่องหายกลางบล็อก | ช่องหายท้ายบล็อก |
|---|---:|---:|---:|
| 1m P | 1 | 29 | 0 |
| 1m M | 2 | 64 | 0 |
| 5m P | 0 | 0 | 0 |
| 5m M | 1 | 0 | 0 |

ต้น/ท้ายหมายถึงช่องหายที่ติดขอบจริง; กลางหมายถึงช่วงที่มีแท่ง observed ทั้งก่อนและหลัง
1m รวม 72 ช่วงขาดต่อเนื่อง: ยาว 1 นาที 54 ช่วง, 2 นาที 13 ช่วง,
3 นาที 4 ช่วง และ 4 นาที 1 ช่วง จึงถูก strict ตัดส่วนใหญ่เพราะช่องสั้น ๆ กลางบล็อก
แต่อาจมีหลายช่องสั้นสะสมรวมมาก ไม่ใช่ทุกวันมีช่องว่างน้อย

กรณีสำคัญ:

- P ของวันเป้าหมาย 29 ก.ย. อ้างอิง 28 ก.ย.: หายรวม 20 นาที แต่ช่วงยาวสุด 4 นาที และหายช่องแรก
- M วันที่ 28 ก.ย.: หาย 15 นาที, M วันที่ 2/7 ต.ค.: หาย 8/9 นาที
- M validation วันที่ 12 ต.ค.: หาย 3 นาทีติดกัน; 14 ต.ค.: หายรวม 4 นาทีแบบช่องเดี่ยว
- M validation วันที่ 15/20 ต.ค.: หายรวม 10/9 นาที จึงไม่ควรถือเป็นกรณีเล็กแม้แต่ละช่วงสั้น
- 5m M วันที่ 26 ส.ค. ไม่มีแท่ง 11:30 ซึ่งเป็นต้นบล็อก; ส่วน P ไม่มีช่องว่างในช่วงที่ตรวจได้

### แท่ง 5m บอกอะไรเกี่ยวกับช่องว่าง 1m

ทั้ง 30 ช่องของ P และ 66 ช่องของ M ที่ไม่มี 1m มีแท่ง 5m ครอบคลุมช่วงนั้น
ตารางราย run ระบุ timestamp และ source line ของแท่ง 5m เหล่านั้นไว้ตรวจย้อนกลับ
สิ่งนี้ยืนยันเพียงว่า feed 5m มีข้อมูลใน bucket ห้านาที ไม่ยืนยันว่าทุกนาทีมี trade
หรือว่าช่องที่ไม่มี 1m เป็น zero-volume จริง และกู้ OHLCV ของนาทีนั้นจาก aggregate ไม่ได้
อาจเป็น no-trade bar omission หรือปัญหา feed; ข้อมูลนี้ยังแยกสาเหตุไม่ได้

ใช้ coverage เป็นหลักฐานประกอบการ audit เท่านั้น ไม่ใช้ 5m เติม 1m ในการทดลองตัวหลักเดี่ยว
โดยเฉพาะแท่ง 5m ที่สิ้นสุดหลังเวลาของช่องหาย ไม่ใช้ย้อนเติมค่ารายนาทีในอดีต
สำหรับแท่ง 5m ที่หายเอง 26 ส.ค. ไม่มีแท่ง 5m ครอบคลุมตัวมันเอง และข้อมูล 1m ยังไม่ครอบคลุมวันนั้น

## นโยบาย A — strict เดิม

Input: ต้องมี P ครบ และบ่ายต้องมี M ครบด้วย; ไม่เติมข้อมูล
base/target: ใช้กฎ endpoint และ cross-frequency เดิมทุกข้อ
การคำนวณ eligibility A ใหม่ตรงกับ manifest strict เดิมทุกแถวของ train/validation
ไฟล์ strict เดิมไม่ถูกเขียนทับ และมี hashes ใน manifest ของงานนี้ไว้ยืนยัน

## นโยบาย B — masked input แบบเสนอ

### เหตุผลและเงื่อนไขรับ input

เสนอ budget ของข้อมูลที่ไม่ทราบไม่เกิน **หนึ่งช่วงห้านาทีต่อ window 60 นาที**:

1. มีวันอ้างอิงและไม่มี timestamp นอกกริด
2. ช่องหายรวมไม่เกิน 5 นาทีต่อบล็อก: coverage อย่างน้อย 55/60 หรือ 91.67%
3. ช่องหายต่อเนื่องไม่เกิน 5 นาที; ข้อนี้ซ้ำซ้อนกับ budget รวมแต่ระบุไว้ชัดสำหรับการตรวจต่อ
4. ช่องแรกและช่องสุดท้ายต้อง observed จริง ห้ามสร้างจุดเริ่มจากข้อมูลหลังช่องหาย
   และไม่ให้ endpoint ของหน้าต่างกลายเป็น stale value

ใช้ budget เป็นระยะเวลาจริงเหมือนกัน: 1m หายได้รวมไม่เกิน 5 ช่อง;
5m หายได้ไม่เกิน 1 ช่องภายในบล็อก โดยยังต้องมีช่องแรก/สุดท้าย
ไม่ได้ตั้งเปอร์เซ็นต์หรือ run limit จากคะแนนโมเดล หรือปรับให้ validation มีตัวอย่าง
กฎถูกเขียนก่อนนับผล B และไม่มีการกวาด threshold หาค่าที่รับวันได้มากที่สุด
**นี่เป็น design proposal ที่ยังไม่ผ่านการยืนยัน** ไม่มีหลักฐานว่า 5 นาทีคือขอบที่ปลอดภัยทางตลาด
จึงไม่ควรใช้ผลจำนวนวันเป็นหลักฐานรับรอง threshold นี้

### แยก input ออกจาก base และ target

- ผ่อนเฉพาะช่องว่าง input P/M; ไม่มี reference day ยังไม่รับ
- base_price ต้องมาจาก observation จริงและผ่าน endpoint/cross-frequency guards เดิม
  ไม่ forward-fill base ไม่ยืมราคาจากอีกความถี่เงียบ ๆ
- target เช้าต้องมี endpoint จริงตาม strict เดิม; ไม่เติม label ที่ไม่ทราบ
- target บ่ายยังเก็บ continuous candidate กับ feed-day-end candidate แยกกันในไฟล์เดิม
  ไม่อ่านค่าในงานนี้ ไม่รวมเป็น target เดียว ไม่เลือก auction แทนผู้ใช้ และไม่อ้าง official close
- เมื่อ endpoint/target ขาดหรือมี conflict ยังตัดทั้ง ANN/CNN แม้ input ผ่าน B
- `data_eligible` หรือ `ann_eligible/cnn_eligible` เป็นสถานะข้อมูลภายใต้ข้อเสนอเท่านั้น
  ไม่ใช่การอนุญาตให้เริ่มฝึก; `builder_ready=False` ทุกแถว

### วิธีแทนค่าที่เสนอ โดยไม่สร้าง observation ปลอม

สำหรับแต่ละบล็อกประมวลผลจากอดีตไปอนาคต:

- observed bar: ใช้ค่าจริง `observed_mask=1`, `volume_observed_mask=1`
- missing bar: ใช้ close ล่าสุดที่ observed **ก่อนช่องนั้นและภายในบล็อกเดียวกัน** เป็น placeholder ของ OHLC
  โดย `observed_mask=0` พร้อม `age_minutes_since_observed`
- ไม่ backfill, interpolate จากแท่งถัดไป, ข้ามคืน, ข้าม P/M หรือใช้ค่า target เติม input
- ไม่ถือ placeholder เป็น high/low/return จริง ไม่แก้ไฟล์ raw CSV
- volume ที่ไม่ทราบคงมีความหมายเป็น missing; ถ้าต้องการ tensor ที่ไม่มี NaN ให้ใช้ตัวเลขกลาง
  เช่น 0 หลัง normalization โดยมี `volume_observed_mask=0` กำกับ ไม่ใช่ volume ซื้อขายเป็นศูนย์
  observed zero-volume ถ้ามีจริงต้องมี mask=1 เพื่อแยกกันได้
- fit normalization/imputer statistics ด้วย train ที่ observed เท่านั้น; validation ใช้ transform เดิม
- ทั้ง timestamp และข้อมูลที่ใช้แทนต้องอยู่ก่อน cutoff ที่อนุญาต; ยังต้องยืนยัน received_at ก่อนใช้จริง

งานนี้เสนอวิธีเท่านั้น ยังไม่สร้าง filled bars, tensors, features หรือ dataset builder

## ANN/CNN ต้องใช้วันเดียวกันและรู้จัก mask

กำหนด eligibility กลางก่อนเลือก representation ภายในแต่ละ policy และแต่ละ round
common_dates ใช้ intersection ของ 1m/5m เพิ่มอีกชั้น; ANN/CNN ใช้รายชื่อเดียวกันจากตาราง eligibility
ไม่มีขั้นตอนเพิ่มหรือตัดวันแยกตามโมเดลเพื่อให้คะแนนดูดี
ถ้า representation ที่เลือกสร้างไม่ได้ ต้องย้อนมาใช้ข้อจำกัดร่วม ไม่คัดวันเงียบ ๆ เฉพาะโมเดล

ANN ควรใช้ฟีเจอร์แบบ missing-aware จาก observed bars เท่านั้น เช่น:

| ฟีเจอร์ | วิธีเมื่อมีช่องว่าง |
|---|---|
| ผลตอบแทนจาก first open ถึง last close | ใช้ anchors จริงที่กฎ B บังคับให้มี |
| ช่วง high/low และ close location | ใช้ observed extrema พร้อม coverage; ระบุว่าเป็น observed range ไม่ใช่ range จริงครบช่วง |
| Realized volatility | รวมเฉพาะ return ที่ปลายทั้งคู่ observed และอยู่ติดกันตามกริด; ไม่เติม return=0 หรือข้ามช่องหายเป็น return หนึ่งนาที |
| ตัววัด volatility ข้างต้น | แนบจำนวน/สัดส่วน valid pairs; ไม่ถือ partial sum เป็น full-window volatility หรือขยายสเกลเดาเอง |
| Volume | ใช้ observed-volume sum/mean พร้อม valid count; ไม่เรียกว่า volume รวมจริงทั้งบล็อก |
| สัดส่วน volume 15 นาทีท้าย | ตัวเศษ/ส่วนใช้ observed เท่านั้น แนบ coverage ของทั้งสองช่วง และ mask เมื่อ denominator เป็นศูนย์/ไม่มีข้อมูล |
| ฟีเจอร์คำนวณไม่ได้ | มี feature_valid_mask; neutral placeholder หลัง train-only transform แทนการตัดวันเฉพาะ ANN |

ANN รับ coverage, missing ratio, longest gap, age และ masks ของฟีเจอร์เพิ่มได้
strict ใช้วิธีคำนวณเดียวกันและ masks เต็ม เพื่อให้ความหมายฟีเจอร์สอดคล้องกัน

CNN ต้องรับ observed/volume masks และ age ควบคู่ค่าตัวเลข และป้องกัน pooling/return channels
นับ placeholder เป็น observation จริง เช่น masked pooling หรือตัวชี้ valid-pair แยกช่อง
ภาพ CNN ต้องกำหนดวิธี encode mask ก่อน ห้ามวาดแท่งเติมแล้วถือว่าเป็นแท่งจริง
ยังไม่ยืนยันแทนอาจารย์ว่าจะใช้ CNN ภาพหรือ 1D CNN; policy นี้ไม่ล็อกสถาปัตยกรรม

## จำนวนวัน train/validation ภายใต้ split เดิม

| Protocol | รอบ | A Train | A Validation | B Train | B Validation |
|---|---|---:|---:|---:|---:|
| common_dates | เช้า | 5 | 2 | 8 | 5 |
| common_dates | บ่าย | 3 | 0 | 4 | 3 |
| full_history_1m | เช้า | 5 | 2 | 8 | 5 |
| full_history_1m | บ่าย | 3 | 0 | 4 | 3 |
| full_history_5m | เช้า | 71 | 5 | 71 | 5 |
| full_history_5m | บ่าย | 70 | 5 | 70 | 5 |

common B validation บ่ายรับ 12/14/19 ต.ค.; ไม่รับ 15/20 ต.ค. เพราะ M หายรวมเกิน budget
train บ่าย B รับ 30 ก.ย., 1/8/9 ต.ค.; ไม่มีการเพิ่มหน้าต่างซ้ำหรือย้ายวัน test มาฝึก
5m ไม่ได้วันเพิ่มจาก B เพราะกรณีขาดเดียวเป็นช่องแรกของ M ซึ่งยังไม่รับตามกฎ anchor
1m common กับ full_history เป็นวันเดียวกันใน snapshot นี้ ไม่นับซ้ำเป็นข้อมูลอิสระเพิ่ม

หากภายหลังเทียบคะแนน A กับ B ต้องแยก:
1. ผลใช้งานบนวัน eligible ของแต่ละ policy พร้อมจำนวนวัน
2. ผลบน intersection วันประเมินของ A/B เพื่อไม่ให้คะแนนต่างเพราะคนละวัน
ภายในแต่ละตารางต้องใช้ ANN/CNN บนวันเดียวกัน; งานนี้ยังไม่มีคะแนนโมเดล

## ข้อเสนอแนะและงานก่อน builder

แนะนำพิจารณา B เป็น **การทดลอง masked representation แบบจำกัด** คู่กับ A ที่คงไว้
เพราะช่วยเก็บกรณีช่องว่างสั้นภายใน window โดยไม่อ้างว่ากู้ราคาจริงได้ ไม่ใช้แทน strict ทั้งหมด
แต่ B common บ่าย train 4 / validation 3 วันยังไม่พอสำหรับ feature search, tuning หรือสรุป ANN/CNN
จึงไม่ควรเริ่มฝึกจากการที่ validation ไม่ว่างแล้ว และไม่เลือกความถี่หลักจากตารางนี้

ก่อน builder ควรเพิ่มประวัติข้อมูลระดับนาที โดยเฉพาะ 1m พร้อม metadata การเก็บ/no-trade policy
และบันทึก received_at/finalized status สำหรับข้อมูลใหม่ ไม่ใช้ข้อมูลชั่วโมงหรือหน้าต่าง target ซ้ำทดแทน
ต้องยืนยัน budget/anchors และความหมาย placeholder/mask, timestamp/session calendar,
base/target endpoint guards, split-adjustment และ target บ่าย/หลักฐาน official close
รวมถึง CNN representation ที่อาจารย์ยอมรับ

สเตปถัดไปหนึ่งสเตป: ตกลงนโยบายช่องว่างและแผนเพิ่มประวัติระดับนาทีก่อนล็อกสัญญา builder
สถานะ B ยัง PROPOSED_NOT_CONFIRMED และไม่ประเมิน test ในขั้นนี้
