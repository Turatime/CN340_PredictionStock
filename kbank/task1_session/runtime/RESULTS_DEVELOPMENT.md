# KBANK Task 1 — ผล train/validation และผู้สมัครที่ล็อก

Run: `dev_20261029_v1` บน branch `feat/kbank-task1-session`
Checkpoint ที่ push แล้ว: `9f25be38b6e1639293272599659666f06856b59a`
โค้ด runtime หลัง checkpoint ยังไม่ commit; แต่ละ trial ระบุ commit และ source_uncommitted=True
พร้อม source hashes/snapshot ในโฟลเดอร์รัน เพื่อแยกโค้ดที่รันจริงจากโค้ดปัจจุบัน

## ขอบเขตที่เสร็จแล้ว

- Builder สำหรับ train/validation: P/M, cutoff, endpoint จริงของ base/target, strict/masked,
  observed/volume masks และการแยก two afternoon proxies
- ตรวจ causal fill, ข้อมูลวันเป้าหมายไม่ไหลเข้า input เช้า, scaler fit เฉพาะ train,
  prediction ไม่ขึ้นกับ validation labels, และวันของ control/ฟีเจอร์เสริมตรงกัน
- วัด naive ก่อนเริ่ม fit โดยใช้วัน/base/target เดียวกับแต่ละกรณี
- จูน 2 configurations ต่อชนิด (width 4/8), seeds 0/1/2, fixed feature set;
  full-history 5m ใช้ expanding train folds 32/10 และ 50/10
- ข้อมูลน้อยใช้ fixed 120 epochs ไม่สร้าง tiny folds; early stopping ของชุดใหญ่ใช้ train tail 8 วัน
  แล้ว fit ใหม่เฉพาะ train ก่อนวัด main validation ของโมเดลนั้นจริง
- ทดลองเพิ่ม observed summaries อีกความถี่แบบจำกัด 4 กรณีบน common_dates
- ไม่เปิด sealed_test, ไม่ numeric-load raw dates >=21 ต.ค., ไม่เปลี่ยน split และไม่ refit train+validation

งบที่กำหนดก่อนรัน: 900 วินาที/ไม่เกิน 180 actual seed trials
จบ finite search space และ supplementary study ใน 156.89 วินาที ไม่ขยาย grid ตามคะแนน:
144 actual seed trials, โมเดล primary/supplementary ที่บันทึก 144 ชุดและ CV อีก 72 ชุด
รวม 216 saved model fits; 228 trial records เมื่อรวม aliases ที่ระบุไว้ชัด
36 primary experiment cases สำเร็จ, 12 ข้ามเพราะ strict บ่ายไม่มี validation
aliases ไม่ใช่การทดลองอิสระเพิ่ม: full_history_1m ซ้ำกับ cohort 1m ของ common,
และ strict/masked full_history_5m มี actual inputs/targets/dates เท่ากันทุกค่า

## เปรียบเทียบ ANN/CNN และความถี่บน common_dates

RMSE บาทของค่าเฉลี่ยคำทำนายราคา seeds 0/1/2; แต่ละแถวใช้วัน validation เดียวกันทุกคอลัมน์
ห้ามเปรียบเทียบ strict กับ masked โดยตรงจากคะแนนคนละวัน

| Policy/target | Train/Val | MLP–1m | CNN–1m | MLP–5m | CNN–5m | Naive |
|---|---:|---:|---:|---:|---:|---:|
| strict เช้า | 5/2 | 4.3728 | 3.0539 | 1.8853 | 2.6884 | 1.5811 |
| masked เช้า | 8/5 | 4.1929 | 3.4551 | 5.1501 | 2.3804 | 2.7928 |
| masked บ่าย continuous | 4/3 | 1.9242 | 2.0730 | 0.9212 | 2.3190 | 2.1602 |
| masked บ่าย feed-day-end | 4/3 | 1.5929 | 2.1469 | 0.7750 | 2.6585 | 1.6330 |
| strict บ่าย ทั้งสองนิยาม | 3/0 | ข้าม | ข้าม | ข้าม | ข้าม | ไม่มี validation |

ค่า neural ที่ดีที่สุดเชิงตัวเลขยังเป็น diagnostic ในตารางนี้ ไม่ใช่หลักฐานความเสถียร:
strict เช้าแย่กว่า naive; masked เช้าแกว่งตาม seed; บ่าย train 4/validation 3 วันน้อยมาก
ตามเกณฑ์ promotion ที่กำหนดก่อนรัน ให้คง naive เป็นคำแนะนำใน common_dates ทุก track
ไม่ได้หมายความว่า neural ไม่ชนะเชิงตัวเลขในสามวันนั้น แต่ยังไม่ผ่านเกณฑ์หลักฐานที่ตั้งไว้

## ผลใช้ประวัติทั้งหมด — แยกจากการเทียบตรง

full_history_1m ไม่มีวันเพิ่มจาก cohort 1m ด้านบน จึงอ้างอิง artifacts เดิมแทนฝึกซ้ำ
full_history_5m มีวันฝึกมากกว่า จึงไม่ใช้ผลด้านล่างฟันธงว่าความถี่ 5m ดีกว่า 1m
strict/masked 5m ได้ชุด actual inputs เดียวกัน จึงมีผลเหมือนกันและรายงานเป็น aliases

| Target | Train/Val | MLP ที่เลือกด้วย train CV | CNN ที่เลือกด้วย train CV | Naive | คำแนะนำ |
|---|---:|---:|---:|---:|---|
| เช้า | 71/5 | 3.0929 | 2.5099 | 2.7928 | Naive; CNN เป็น diagnostic |
| บ่าย continuous | 70/5 | 1.9677 | 2.1327 | 1.9494 | Naive |
| บ่าย feed-day-end | 70/5 | 1.6193 | 1.6368 | 1.6125 | Naive |

CNN เช้า 5m full-history: width=8, kernel=3 แท่ง (15 นาที), pointwise convolution,
masked pooling, learning_rate=0.005, weight_decay=0.1, ใช้ P เพียงบล็อกเดียว
มี 9 sequence channels และ calendar sin/cos พร้อม validity masks ตาม preprocessing ที่บันทึก
validation RMSE ราย seed = 2.7004 / 2.6459 / 2.3652 บาท; ส่วนเบี่ยงเบน 0.1469
ensemble RMSE 2.5099 เทียบ naive 2.7928 บนห้าวันเดียวกัน
epochs ที่ train-tail เลือกต่างกันเป็น 41 / 1 / 6 ตาม seed จึงไม่ควรอ้างการฝึกนิ่งจาก std อย่างเดียว
validation สองช่วงตามเวลาได้ 2.4393 vs naive 2.7080 (3 วัน) และ 2.6122 vs 2.9155 (2 วัน)
แต่ seed 0 ในช่วงหลังได้ 2.9420 เทียบ naive 2.9155 จึงไม่ผ่านกฎใน training_plan.json
ที่ต้องให้ **ทุก seed ชนะทั้งสองช่วง** แม้ ensemble และคะแนนรวมจะดีขึ้น
การ audit พบว่า implementation รุ่นแรกตรวจทุก seed เฉพาะคะแนนรวม และตรวจสองช่วงเฉพาะ ensemble
จึงแก้ selection gate ให้ตรงกับข้อความที่กำหนดก่อนรัน ไม่ได้เพิ่ม threshold ใหม่หรือจูนจาก test
lock v2 แนะนำ naive ทุก track โดยเก็บ CNN ไว้เป็น diagnostic; ไม่ใช่ข้อสรุปว่า CNN ไม่มีประโยชน์

## ฟีเจอร์อีกความถี่ — paired control

เลือก neural finalist จาก validation แล้วเพิ่ม summaries ของอีกความถี่ด้วย config เดิมเพียงหนึ่งชุด
ใช้วัน/base/target เดียวกับ primary และใช้ seeds ครบ ไม่มี stacking ไม่มีคำทำนายอีกโมเดลเป็นฟีเจอร์

| Common track | ตัวหลักอย่างเดียว | เพิ่มอีกความถี่ | ผล |
|---|---:|---:|---|
| strict เช้า MLP–5m | 1.8853 | 3.1941 | ไม่เพิ่ม |
| masked เช้า CNN–5m | 2.3804 | 4.4424 | ไม่เพิ่ม |
| masked บ่าย continuous MLP–5m | 0.9212 | 1.4793 | ไม่เพิ่ม |
| masked บ่าย feed-day-end MLP–5m | 0.7750 | 1.2985 | ไม่เพิ่ม |

ทุกกรณีแย่ลง จึงล็อก primary-only; ไม่ขยายการค้นหาฟีเจอร์เพื่อไล่คะแนน
full_history ไม่ทำ augmentation ตามงบที่กำหนดไว้ ไม่ลด train cohort เงียบ ๆ ให้เหลือเฉพาะวันที่มี 1m

## Artifacts และความถูกต้อง

ใน `kbank/task1_session/runs/dev_20261029_v1/`:

- `training_plan.json`, `provenance.json`, `source_snapshot/`: แผนก่อนรันและโค้ดที่ใช้จริง
- `naive_baseline_scores.csv`, `naive_daily_predictions.csv`: baseline ก่อน fit
- `all_trials.csv`, `all_cases.json`: ทุก config/seed/วัน/คะแนน รวมเหตุผลข้ามและ alias
- `trials/`: โมเดล torch, preprocessing, loss/epochs, predictions รายวัน และ CV folds
- `cases/`: dataset เฉพาะ development, metadata/cutoff และ ensemble predictions
- `configuration_lock_v2.json`: **lock ที่ใช้อ้างอิงต่อ** รวม policy/input/features/config,
  target definition, seed aggregation, epochs/artifact hashes และ recommended naive/neural แยกชัด
- `artifact_verification.json`: โหลดโมเดล 144 + CV 72 ชุดกลับมาตรวจผ่าน;
  คำทำนายเทียบกับไฟล์ที่ให้คะแนนเดิมต่างสูงสุด 0 บาท เมื่อ replay ด้วย batch เดิม
- `final_test_readiness_v2.json`: ส่วนที่พร้อม/ยังไม่พร้อม; ยังไม่มี test runner และยังไม่อนุญาต test
- `postprocessing_notes.json`, `failure.json`: ประวัติข้อผิดพลาดและการแก้โดยไม่ฝึกซ้ำ

รันเดิม exit 1 ตอนปิด logger เพราะชื่อ field elapsed_seconds ซ้ำ หลังบันทึก artifacts/locks/report ครบแล้ว
เก็บ failure.json และ original source snapshot ไว้ แก้ logger สำหรับรันในอนาคต และยืนยัน artifacts ซ้ำ
การตรวจครั้งแรก replay train+validation เป็น batch เดียวพบความคลาด float32 เล็กน้อย
จึงแก้ให้ replay แยก batch เหมือนการให้คะแนนเดิม ไม่ได้ผ่อน tolerance หรือเปลี่ยน weights/config/คะแนน
`configuration_lock_v2.json` ใช้ readiness และ selection gate ที่ตรวจแล้ว; original locks รวม v1 ยังคงอยู่เพื่อ audit
การแก้ selection gate ไม่เปลี่ยนตัวเลขคะแนน โมเดล หรือ hyperparameters ใด ๆ และไม่มีการฝึกซ้ำ

## ก่อน final test

พร้อม: builder/train-only preprocessing ผ่าน checks, fitted artifacts โหลดได้,
config/features/policy/seeds/targets ล็อกแล้ว และ naive baseline แยกต่อ track

ยังไม่พร้อมเปิด test โดยอัตโนมัติ:

1. ต้องได้รับคำสั่งเปิด final test และสร้าง entry point ที่โหลด lock โดยไม่จูนเพิ่ม
   runtime ปัจจุบันจงใจบล็อก test ไม่มีการรัน test หรือ train+validation refit
2. target บ่ายยังต้องตกลงว่าจะประเมินทั้งสอง proxy เป็นงานแยกต่อไปหรือโจทย์ต้องการนิยามใด
   ห้ามใช้ validation/test เลือกความหมาย และยังไม่อ้าง feed-day-end เป็น official close
3. ต้องยอมรับข้อจำกัดวันน้อย โดยเฉพาะ common บ่ายและ strict บ่ายที่ไม่มี validation
   ควรเพิ่มประวัตินาทีสำหรับข้อสรุปที่น่าเชื่อถือกว่า ไม่สร้างหน้าต่างซ้ำเพิ่มจำนวน target
4. provider timestamp, received_at, calendar/halts, split adjustment และแหล่ง official close
   ยังไม่ยืนยันภายนอก ถ้าเกณฑ์งานต้องใช้ราคาปิดทางการต้องจัดการก่อนประเมินนั้น

ไม่มีการ commit/push เพิ่มหลัง checkpoint และไม่แตะงาน untracked เดิม
ผล validation ในรายงานนี้เป็นของโมเดลที่ fit เฉพาะ train ที่บันทึกไว้ ไม่ใช่ผลของโมเดล refit ใหม่
