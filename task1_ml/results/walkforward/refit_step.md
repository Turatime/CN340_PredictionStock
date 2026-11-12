# การวิเคราะห์ความอ่อนไหวของความถี่การเทรนใหม่ (Refit Step Sensitivity: 1, 5, 20 วัน)

รายงานนี้เปรียบเทียบผลลัพธ์ walk-forward ของ Task 1 ML เมื่อเปลี่ยนความถี่ในการเทรนใหม่ (Refit Step):
- **Step 1 (1 วัน)**: เทรนใหม่ทุกวัน (`--step 1`)
- **Step 5 (5 วัน)**: ค่ามาตรฐาน v3 (`--step 5`)
- **Step 20 (20 วัน)**: เทรนใหม่ทุกเดือน/20 วันทำการ (`--step 20`)

โมเดลที่นำมาประเมินอ้างอิงจากโมเดลที่ v3 เลือก (หรือตัวเลือก ML ที่ดีที่สุดกรณี fallback เป็น naive):

| หุ้น | รอบ | โมเดล (Approach) | v3 Decision | Step 1 (1 วัน) | Step 5 (v3 เดิม) | Step 20 (20 วัน) | Max Diff | v3 SE | ต่างกันเกิน 1 SE? | สรุป |
|---|---|---|---|---|---|---|---|---|---|---|
| ADVANC | afternoon | HistGB (unified) | `HistGB` | N/A | 0.9698 ± 0.0132 | N/A | N/A | 0.0132 | รอผล | ข้อมูลผลลัพธ์ยังไม่ครบทุก step |
| ADVANC | morning | HistGB (unified) | `naive` | N/A | 0.9985 ± 0.0145 | N/A | N/A | 0.0145 | รอผล | ข้อมูลผลลัพธ์ยังไม่ครบทุก step |
| KBANK | afternoon | RandomForest (unified) | `naive` | N/A | 1.0000 ± 0.0000 | N/A | N/A | 0.0000 | รอผล | ข้อมูลผลลัพธ์ยังไม่ครบทุก step |
| KBANK | morning | HistGB (unified) | `HistGB` | N/A | 0.9927 ± 0.0068 | N/A | N/A | 0.0068 | รอผล | ข้อมูลผลลัพธ์ยังไม่ครบทุก step |

## ข้อสังเกตและสรุปผล

- *หมายเหตุ*: ขณะนี้ไฟล์ผลลัพธ์ของ step 1 (`v3-step1`) หรือ step 20 (`v3-step20`) ยังไม่ได้ถูกรันเต็ม
- ตารางด้านบนจะได้รับการอัปเดตอัตโนมัติเมื่อรันคำสั่งครบทั้ง 3 ชุด

## คำสั่งสำหรับรันการทดลอง (ห้ามรันในขณะเครื่องมีโหลดสูง):
```bash
python -m task1_ml.walkforward --tag v3-step1  --windows-tag v2 --max-feats 5 --corr-max 0.8 --grid strong --step 1
python -m task1_ml.walkforward --tag v3-step20 --windows-tag v2 --max-feats 5 --corr-max 0.8 --grid strong --step 20
# สำหรับ step 5 ใช้ผลจาก tag v3 เดิมได้ทันที
```