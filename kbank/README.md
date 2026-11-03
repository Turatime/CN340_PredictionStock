# KBANK (ยังไม่ได้ทำ)

แยกโฟลเดอร์จาก `advanc/` และจะใช้โครงเดียวกัน:

```
kbank/
├── ml/
│   ├── task1_price/      ทายราคาอีก 15 นาที (RMSE)
│   └── task2_direction/  ทายทิศทางอีก 15 นาที
└── cnn/
    ├── task1_price/
    └── task2_direction/
```

ข้อมูลอยู่แล้วใน `data/KBANK_1m.csv` และ `data/KBANK_5m.csv` โค้ดของ `advanc/ml/task1_price/` รับชื่อหุ้นผ่าน `config.TICKER` จึงคัดลอกโครงมาแล้วเปลี่ยน ticker ได้ แต่ต้องทำ feature selection และจูนใหม่สำหรับ KBANK (ห้ามใช้ feature หรือค่าที่จูนจาก ADVANC ตรงๆ)
