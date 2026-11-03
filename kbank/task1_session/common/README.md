# KBANK Task 1 — ข้อมูลกลางสำหรับตรวจทาน

Snapshot: 29 ตุลาคม 2026, timezone `Asia/Bangkok`, branch `feat/kbank-task1-session`.
เอกสารและตารางชุดนี้เป็นข้อกำหนดทดลองเบื้องต้น ไม่ใช่ dataset builder หรือโมเดล และยังไม่พร้อมเริ่มฝึก
ANN/CNN ไม่มีการเลือกฟีเจอร์ จูนโมเดล คำนวณคะแนน หรือเลือกนิยาม target บ่ายในขั้นนี้

อ่านตามลำดับ: [DATA_CONTRACT.md](DATA_CONTRACT.md) → [REVIEW_REPORT.md](REVIEW_REPORT.md).

| ไฟล์ | เนื้อหาและหน่วยหนึ่งแถว |
|---|---|
| `DATA_CONTRACT.md` | นิยามเวลา บล็อก input ราคาฐาน target ผู้สมัคร กฎคุณภาพ และประเด็นค้าง |
| `REVIEW_REPORT.md` | ผลตรวจ จำนวนตัวอย่าง เหตุผลตัดวัน ขอบเขตแบ่งชุด และข้อจำกัด |
| `review_rows.csv` | 204 แถว: วันเป้าหมาย × รอบ × ความถี่; deadline, input, base, แหล่งข้อมูล และสถานะคุณภาพ |
| `block_quality.csv` | 204 แถว: วันเป้าหมาย × ความถี่ × บล็อก P/M; วันอ้างอิง ขอบเวลา expected/observed และ timestamp ที่หาย |
| `cross_frequency_checks.csv` | 80 แถว: 20 วันร่วม × 4 การตรวจ; ราคาเช้า ต่อเนื่อง ท้ายวัน และวันก่อนหน้า พร้อม source line; ไม่มีค่าราคา |
| `split_manifest.csv` | 244 แถว: protocol × วันเป้าหมาย × รอบ; วันทุกวันรวมวันที่ไม่ผ่าน พร้อมเหตุผลและ split |
| `sample_counts.csv` | 6 แถว: จำนวนผ่าน/ไม่ผ่านและ train/validation/test ต่อ protocol ต่อรอบ |
| `development_labels.csv` | 184 แถว: labels/ผู้สมัครและราคาฐานของ train/validation เท่านั้น รวมวันที่ไม่ผ่านเพื่อการ audit |
| `audit_manifest.json` | SHA-256 ของ CSV ต้นทาง/ผลลัพธ์ ช่วงข้อมูล ขอบเขต split จำนวนตัวอย่าง และผลตรวจเชิงโครงสร้าง |
| `sealed_test/README.md` | ขอบเขตการแยก test และข้อจำกัดของการปกปิด |
| `sealed_test/labels.csv` | 20 แถว: labels/ผู้สมัครของ test; ไม่ใช้พัฒนา เลือกฟีเจอร์ หรือเลือกข้อกำหนด |
| `sealed_test/inputs.csv` | 20 แถว: base_price ของ test; แยกไว้ด้วยเพราะ base บ่ายคือราคาที่เป็น target เช้า |

คำว่า `data_eligible=True` หมายถึงผ่านเกณฑ์คุณภาพแบบเข้มของ snapshot นี้เท่านั้น
ทุกแถวใน `split_manifest.csv` ยังมี `builder_ready=False` เพราะมีข้อกำหนดที่ต้องตกลง
โดยเฉพาะ target บ่ายและนโยบาย timestamp/ปฏิทิน/เวลารับข้อมูล

ไม่ควรอ่าน `sealed_test/` ระหว่างพัฒนา และห้ามใช้ `development_labels.csv` โดยไม่ join
`split_manifest.csv` แล้วกรอง protocol, round และ `data_eligible` ก่อน
แถวที่ถูกตัดยังคงอยู่เพื่อให้ตรวจสอบได้ ไม่ได้เป็นตัวอย่างฝึกโดยอัตโนมัติ

ข้อมูลร่วมไม่ได้เลือก 1m หรือ 5m เป็นตัวหลัก และไม่ตัดสินระหว่าง CNN จากภาพกับ 1D CNN
ให้ ANN/CNN ใช้วัน target และข้อกำหนดแหล่งข้อมูลเดียวกันเมื่อพัฒนาในขั้นถัดไป
