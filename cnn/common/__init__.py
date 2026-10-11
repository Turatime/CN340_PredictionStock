"""
cnn/common: โค้ดที่ทุก task ของ CNN ใช้ร่วมกัน
  imaging.py    ตาราง OHLCV -> รูป 2 มิติ (candle / stft / cwt / gaf)
  splits.py     แบ่ง Train / Val / Test แบบ 3-Fold Rolling Walk-Forward (เหมือน run.py ของ task เดิม)
  cnn_model.py  โครงสร้าง ConvNet ตาม Sheet Final + ตารางขนาด output / จำนวนพารามิเตอร์
  trainer.py    ฝึก CNN (Adam, early stopping) และทำนาย
  wfv.py        วนฝึก/เลือกรูปแบบรูปบน Inner Val/ทดสอบบน Test ทั้ง 3 fold
  metrics.py    metric ของ regression / classification
  cnn_plots.py  กราฟที่ใช้ร่วมกัน (loss curve, filter, feature map, เทียบรูปแบบรูป)
  report.py     อัปเดตตารางผลใน README อัตโนมัติ
"""
