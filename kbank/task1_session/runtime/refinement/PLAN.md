# แผนปรับรุ่น v2 — บันทึกก่อนเริ่มฝึก

อ่านผลเดิมใน runs/dev_20261029_v2/OLD_RESULTS_AUDIT.md และ old_selected_cases.csv แล้ว
พบ small-cohort train fit ใกล้ศูนย์แต่ validation แย่/แกว่ง เช่น MLP1m masked เช้า 0.3557/4.1929
และ naive 4.3732/2.7928; ไม่พบ bug ใน scaling/roundtrip/scaler scope หรือ gate v2 ที่อธิบายคะแนนนี้
ไม่เปลี่ยน loss เดิมให้เป็น price-weighted loss: scaled-return MSE เป็น objective ที่ถูกต้อง
แม้ไม่ตรงกับ price MSE ทุกน้ำหนัก และ selection เดิมวัด price RMSE จริง

CNN5m เช้า 2.3804 กับ 2.5099 ใช้ validation input/base/label เท่ากันทุกค่า แต่ train 8 กับ 71 วัน
target mean ที่ fit ได้ต่างกัน -67.6611 กับ +20.0636 bps; scale 170.1403 กับ 133.7836
และ epochs 120/120/120 กับ 41/1/6 จึงมีเหตุผลทดลอง prior ที่ยึด naive แทน mean-return ของชุดเล็ก
ไม่อ้างว่าสองรันเดิมแยกผลของ train size/scaler/epochs เชิงเหตุได้แล้ว

ทดลองสอง variants เท่านั้น (ไม่เกินสามประเด็น: baseline anchor, ลด capacity, เพิ่ม output regularization):

1. **anchored:** ขนาด/LR/weight decay เท่ารุ่นเดิมที่เลือกใน case นั้น แต่ target เป็น return/scale
   ที่ไม่ลบ mean และ init output head เป็นศูนย์ จึงเริ่มด้วย naive แน่นอน
2. **compact_shrink:** anchor เหมือนข้อแรก ลด width เหลือ 2 และเพิ่ม lambda=1 ต่อ normalized
   predicted-return squared เพื่อ shrink กลับ naive ข้อนี้เป็น bundle ไม่แยกอ้างเหตุจาก width กับ penalty

ไม่เพิ่มขนาดโมเดล ไม่เพิ่มฟีเจอร์ ไม่ยกเลิก mask ไม่เปลี่ยนนิยามราคาหรือ split
fixed features เหมือนเดิม; normalization/imputation fit observed train เท่านั้น
ยังใช้ normalized-return MSE เป็น data loss; บันทึก penalty และ total loss แยกกัน
early stopping เฉพาะ train tail เดิม และเพิ่ม epoch 0 (initial naive) เป็นตัวเลือกของการฝึกแบบ anchor
เป็นการออกแบบการฝึกใหม่ ไม่ถือว่า omission ของ epoch 0 ในโมเดลเดิมเป็น bug
เลือก epoch แล้ว refit เฉพาะ train ก่อนวัด validation ของโมเดลที่บันทึกนั้นจริง

งบ: 600 วินาที / ไม่เกิน 150 actual seed trials คาด 132 ถ้า cohort ไม่เปลี่ยน
2 variants × seeds 0/1/2 เท่ากันทุก case; byte-identical aliases reuse อย่างเปิดเผย
folds 32/10 และ 50/10 เฉพาะ train>=60; ชุดเล็ก fixed 120 epochs ไม่มี tiny folds
strict บ่ายที่ไม่มี validation ยังคงข้าม ไม่เปลี่ยน split ให้ทดลองได้

เลือก config ใหม่ด้วย train CV เมื่อทำได้ มิฉะนั้นใช้ validation แบบ exploratory
เทียบผู้สมัครใหม่กับรุ่นเดิมที่ล็อกบนวันเดียวกัน แล้วใช้ gate v2 เดิมทุกข้อโดยไม่ผ่อน
เก็บ candidate เดิมถ้าดีกว่า ไม่บังคับให้ v2 หรือ neural เป็นผู้ชนะ
ไม่ทำ augmentation/stacking ใหม่ และไม่เปิด sealed_test

validation ชุดนี้ถูกใช้ซ้ำจาก v1 และถูกใช้สร้างสมมติฐานแล้ว ผลใหม่จึงเป็น adaptive development
ไม่ใช่หลักฐานอิสระ ไม่ใช่ confirmation ของ generalization; ต้องรายงานทุก variant รวมที่แย่ลง
เก็บ baseline artifacts/locks เดิมไว้ทั้งหมด และ hash ตรวจว่าไม่ถูกแก้
