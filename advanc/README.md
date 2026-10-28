# ADVANC

แยกจาก `kbank/` แต่ละหุ้นแยก ML กับ CNN และแยก Task 1 (ราคา) กับ Task 2 (ทิศทาง)

```
advanc/
├── ml/
│   ├── task1_session/     Task 1 ตาม flow จริง: ทายราคาปิดช่วงเช้า (ส่งก่อน 09:30) และราคาปิดวัน (ส่งก่อน 13:00)
│   ├── task1_price/       งานก่อนหน้า: ทายราคาอีก 15 นาที ทั้ง 1m และ 5m (เก็บไว้เทียบ ใช้โค้ดร่วมกัน)
│   └── task2_direction/   แผน (README.md)
└── cnn/
    ├── task1_price/       แผน
    └── task2_direction/   แผน
```

Task 1 ทายวันละ 2 รอบ: หลังตลาดปิดทายราคาปิดช่วงเช้าของวันทำการถัดไป และหลัง 12:30 ทายราคาปิดของวันนั้น

วิธีรัน ML Task 1 (จากโฟลเดอร์ `Stock trading/`):

```bash
~/.venvs/cn340-cnn/bin/pip install -r requirements.txt
~/.venvs/cn340-cnn/bin/python scripts/fetch_intraday.py --tickers ADVANC --intervals 1h
~/.venvs/cn340-cnn/bin/python -m advanc.ml.task1_session.run
```

รายละเอียดและผลอยู่ที่ `advanc/ml/task1_session/README.md` (งาน 15 นาทีเดิมอยู่ที่ `advanc/ml/task1_price/README.md`)
