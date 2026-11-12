# รัน CNN แท่งเทียน บน Mac (ทดลองเงา ไม่เปลี่ยนคำตอบที่ส่ง)

1. คัดลอกไฟล์ `run_candle_cnn.py`, `analyze_candle.py`, `sweep_predictions.csv` ไปไว้ในโฟลเดอร์ `kbank_intraday` (ที่มี `dataset.py` และ `data/`)
2. เปิดเทอร์มินัลในโฟลเดอร์นั้น แล้วรัน
   ```
   source .venv/bin/activate
   python3 -c "import torch; print(torch.__version__)"     # ต้องไม่ error
   python3 run_candle_cnn.py --repo . --out candle_out --stub    # ทดสอบท่อข้อมูล ~10 วินาที (ยังไม่ใช่ CNN)
   python3 run_candle_cnn.py --repo . --out candle_out           # รันจริง (ตามที่ประกาศไว้) ประมาณ 10-30 นาที
   python3 analyze_candle.py candle_out/candle_predictions.csv sweep_predictions.csv
   ```
3. ถ้าช้าเกินไป ใช้ `--seeds 1` ได้ แต่ต้องเขียนในรายงานว่าไม่ใช่การตั้งค่าที่ประกาศไว้
4. ผลลัพธ์ถูกเขียนใน `candle_out/` และ `candle_summary.csv` ไม่แตะ `results/blind_test/`
5. ผลจาก `--stub` คือ Logistic บนพิกเซล ไม่ใช่ CNN ห้ามเอาไปรายงานเป็นผล CNN
