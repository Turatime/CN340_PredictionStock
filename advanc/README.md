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

Task 1 ทายวันละ 2 รอบ: ราว 09:15 ทายราคาปิดช่วงเช้าของวันนั้น และหลัง 12:30 ทายราคาปิดของวันนั้น

วิธีรัน ML Task 1 (จากโฟลเดอร์ `Stock trading/`):

```bash
~/.venvs/cn340-cnn/bin/pip install -r requirements.txt -r requirements-dev.txt
~/.venvs/cn340-cnn/bin/python -m advanc.ml.task1_session.predict --round morning     # ส่งก่อน 09:30
~/.venvs/cn340-cnn/bin/python -m advanc.ml.task1_session.predict --round afternoon   # ส่งก่อน 13:00
~/.venvs/cn340-cnn/bin/python -m pytest tests/task1_session -q
```

ค่าที่ใช้ทายจริงล็อกไว้ที่ `advanc/ml/task1_session/results/live/config.json` (เลือกใหม่เมื่อ 29 ต.ค. 2026 ด้วย train ถึง 29 เม.ย. และ val 30 เม.ย.-28 ต.ค.)

รายละเอียดและผลอยู่ที่ `advanc/ml/task1_session/README.md` (งาน 15 นาทีเดิมอยู่ที่ `advanc/ml/task1_price/README.md`)
