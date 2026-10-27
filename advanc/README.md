# ADVANC

แยกจาก `kbank/` แต่ละหุ้นแยก ML กับ CNN และแยก Task 1 (ราคา) กับ Task 2 (ทิศทาง)

```
advanc/
├── ml/
│   ├── task1_price/       ทำแล้ว: ทายราคาอีก 15 นาที ทั้ง 1m และ 5m (RMSE)
│   └── task2_direction/   แผน (README.md)
└── cnn/
    ├── task1_price/       แผน
    └── task2_direction/   แผน
```

ทุก task ทายตอนแท่งปิด ทุกแท่งในช่วงเช้า 10:00-12:30 และบ่าย 14:00-16:30 มองไปข้างหน้า 15 นาที ในช่วงเดียวกันของวันเดียวกัน

วิธีรัน ML Task 1 (จากโฟลเดอร์ `Stock trading/`):

```bash
~/.venvs/cn340-cnn/bin/pip install -r requirements.txt
~/.venvs/cn340-cnn/bin/python advanc/ml/task1_price/run.py
```

รายละเอียดและผลอยู่ที่ `advanc/ml/task1_price/README.md`
