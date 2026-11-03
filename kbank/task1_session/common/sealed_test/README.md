# Test holdout — แยกจากงานพัฒนา

วัน test ร่วมทุก protocol: 21, 22, 26, 27, 28 ตุลาคม 2026

- `labels.csv`: 20 แถว (5 วัน × 2 รอบ × 2 ความถี่), รวมวันไม่ผ่านเพื่อ audit เท่านั้น
  เก็บ morning proxy และผู้สมัครบ่ายสองแบบ ไม่มี target บ่ายที่ถูกเลือก และ target_verified=False
- `inputs.csv`: base_price ของ 20 แถวเดียวกัน เก็บแยกเพราะ base บ่ายเปิดเผย target เช้าได้
- ระหว่างพัฒนาใช้เพียง quality/split metadata ในโฟลเดอร์แม่ ไม่อ่านราคาที่นี่เพื่อเลือกข้อกำหนด
- ไม่ฝึก จูน early-stop หรือเลือกฟีเจอร์ด้วย labels เหล่านี้
- การเปิดประเมินภายหลังต้องล็อก target definition, นโยบาย missing, features และ hyperparameters ก่อน
- นี่เป็นการแยกทางไฟล์ ไม่ใช่การปิดสิทธิ์หรือ encryption; raw CSV ยังอ่านได้
  และข้อมูลบางวันเคยถูกตรวจในบทสนทนาก่อนหน้า จึงไม่อ้างว่าเป็น blind test ที่ไม่เคยเห็น
- ไม่ต้องย้าย label test มา development เพื่อแก้ปัญหา validation บ่ายว่าง
