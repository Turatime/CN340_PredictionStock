# การวิเคราะห์ความอ่อนไหวของความถี่การเทรนใหม่ (Refit Step Sensitivity: 1, 5, 20 วัน)

รายงานนี้เปรียบเทียบผลลัพธ์ walk-forward ของ Task 1 ML เมื่อเปลี่ยนความถี่ในการเทรนใหม่ (Refit Step):
- **Step 1 (1 วัน)**: เทรนใหม่ทุกวัน (`--step 1`)
- **Step 5 (5 วัน)**: ค่ามาตรฐาน v3 (`--step 5`)
- **Step 20 (20 วัน)**: เทรนใหม่ทุกเดือน/20 วันทำการ (`--step 20`)

โมเดลที่นำมาประเมินอ้างอิงจากโมเดลที่ v3 เลือก (หรือตัวเลือก ML ที่ดีที่สุดกรณี fallback เป็น naive):

| หุ้น | รอบ | โมเดล (Approach) | v3 Decision | Step 1 (1 วัน) | Step 5 (v3 เดิม) | Step 20 (20 วัน) | Max Diff | v3 SE | ต่างกันเกิน 1 SE? | สรุป |
|---|---|---|---|---|---|---|---|---|---|---|
| ADVANC | afternoon | HistGB (unified) | `HistGB` | 0.9688 ± 0.0136 | 0.9698 ± 0.0132 | 0.9827 ± 0.0086 | 0.0138 | 0.0132 |  ใช่ (เกิน) | ต่างกันเกิน 1 SE |
| ADVANC | morning | HistGB (unified) | `naive` | 1.0015 ± 0.0147 | 0.9985 ± 0.0145 | 0.9977 ± 0.0186 | 0.0038 | 0.0145 |  ไม่เกิน | ไม่เกิน 1 SE |
| KBANK | afternoon | RandomForest (unified) | `naive` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9996 ± 0.0007 | 0.0004 | 0.0000 |  ไม่เกิน | ข้อมูล SE ไม่เพียงพอ |
| KBANK | morning | HistGB (unified) | `HistGB` | 1.0034 ± 0.0086 | 0.9927 ± 0.0068 | 1.0053 ± 0.0058 | 0.0126 | 0.0068 |  ใช่ (เกิน) | ต่างกันเกิน 1 SE |

## ข้อสังเกตและสรุปผล

- **ผลลัพธ์**: มีบางกรณีที่ผลต่างของ ratio เกิน 1 SE ได้แก่: ADVANC afternoon (HistGB), KBANK morning (HistGB)
- ความถี่ในการ refit ส่งผลต่อประสิทธิภาพโมเดลอย่างมีนัยสำคัญในชุดข้อมูลดังกล่าว

## คำสั่งสำหรับรันการทดลอง (ห้ามรันในขณะเครื่องมีโหลดสูง):
```bash
python -m task1_ml.walkforward --tag v3-step1  --windows-tag v2 --max-feats 5 --corr-max 0.8 --grid strong --step 1
python -m task1_ml.walkforward --tag v3-step20 --windows-tag v2 --max-feats 5 --corr-max 0.8 --grid strong --step 20
# สำหรับ step 5 ใช้ผลจาก tag v3 เดิมได้ทันที
```