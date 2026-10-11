# สถานะงาน CNN (KBANK)

> อัปเดตล่าสุด: 2026-10-11 · branch `feat/cnn-kbank` (แตกจาก `main`, commit แล้ว 2026-10-11)

---

## 1. เป้าหมาย (ต้องทำอะไร)

1. เอาเนื้อหา CNN จาก `Sheet Final/` (lecture_5.pdf + Image.pdf) มาใช้กับโปรเจกต์ Stock trading
2. ข้อมูลหุ้นเป็น **ตาราง** → ต้องแปลงเป็น **รูป** ก่อน จึงจะใช้ **2D CNN** ได้ (ตามตัวอย่าง spectrogram ที่อาจารย์เปิดให้ดูในห้อง)
3. จัดโครงเป็น `cnn/kbank/task1–4` แต่ละ task ทำแบบเดียวกับ `task1_next_day_price/` เดิม
   (`run.py`, `features/`, `models/`, `visualization/`, `backtest/`, `plots/`, `README.md`)
   มี Train / Val / Test และได้ผลจากโมเดล CNN
4. ทำ KBANK ก่อน (ADVANC ทีหลัง)

---

## 2. ทำไปแล้ว ✅

| # | งาน | ไฟล์ / หมายเหตุ |
|---|---|---|
| 1 | สร้าง branch `feat/cnn-kbank` | commit แล้ว (รูป `*.npz` ถูก ignore สร้างใหม่ด้วย `build_dataset.py`) |
| 2 | แปลงตาราง → รูป 4 แบบ (1 วัน = 1 รูป) | `build_dataset.py`, `common/imaging.py` → `kbank/images/*.npz` |
|   | `candle` แท่งเทียน 32 วัน (64x64) · `stft` spectrogram (17x25) · `cwt` wavelet (32x64) · `gaf` (64x64) | 1,227 รูปต่อแบบ (2021-04-07 → 2026-08-27, หลังตัดแท่งค้าง Volume = 0) |
| 3 | ตรวจ data leakage ของรูป (`--selfcheck`) | ผ่านทั้ง 4 แบบ: รูปวัน t ไม่ขึ้นกับข้อมูลหลังวัน t |
| 4 | แบ่ง Train / Val / Test แบบเดียวกับ task เดิม | `common/splits.py`: 3-Fold Rolling Walk-Forward, embargo 5 วัน, Inner-Train 80% / Inner-Val 20% |
| 5 | โมเดล CNN ตาม Sheet Final | `common/cnn_model.py`: [Conv 3x3 (P=1,S=1) → ReLU → MaxPool 2x2] x 3 → Flatten → Dropout → FC (~3.6k–4.6k พารามิเตอร์) |
| 6 | การฝึก | `common/trainer.py`: Adam, early stopping, เฉลี่ย 3 seed · Task 1 = MSE · Task 2/3 = BCE ถ่วงน้ำหนัก (กันทายคลาสเดียว) |
| 7 | ขั้นตอน WFV (เลือกแบบรูปด้วย Inner-Val → ฝึก Train-Full → ทดสอบ Test ครั้งเดียว) | `common/wfv.py` |
| 8 | Metric / กราฟ / ต้นทุนเทรด / อัปเดต README อัตโนมัติ | `common/metrics.py`, `common/cnn_plots.py`, `common/trading.py`, `common/report.py` |
| 9 | Task 1 ราคาวันถัดไป | `kbank/task1_next_day_price/` (ครบทุกโฟลเดอร์ย่อย) |
| 10 | Task 2 ขึ้น/ลงวันถัดไป | `kbank/task2_next_day_direction/` |
| 11 | Task 3 คู่/คี่วันถัดไป | `kbank/task3_next_day_evenodd/` |
| 12 | Task 4 เทรดจากสัญญาณ CNN (Long-only + ค่าคอม + slippage) | `kbank/task4_trading/` |
| 13 | รันทุกอย่างในคำสั่งเดียว | `run_all.py` (task1–3 พร้อมกัน แล้วต่อด้วย task4) |
| 14 | ทดสอบ pipeline แบบเร็ว (`CNN_QUICK=1`) | ผ่านทุก task |
| 15 | ติดตั้ง torch | Python 3.9 + torch 2.2.2 (เครื่องนี้เป็น Mac Intel ใช้ Python 3.14 ไม่ได้) · `requirements-cnn.txt` |
| 16 | README ของแต่ละ task (ส่วนอธิบาย) | ส่วน "ผลลัพธ์" `run.py` เขียนเองตอนรันเสร็จ |

| 17 | **รันฝึกจริงครบทั้ง 4 task** (7.2 นาที, 3 seed) | log: `kbank/logs/` · ผลและกราฟอยู่ใน `kbank/<task>/backtest|plots` และส่วน "ผลลัพธ์" ของ README แต่ละ task |

| 18 | **ตรวจตามเช็กลิสต์ + แก้ 2026-10-11** (รันใหม่ 7.8 นาที) | ดูหัวข้อ "แก้ไข 2026-10-11" ด้านล่าง |

### แก้ไข 2026-10-11 (ตรวจเทียบเช็กลิสต์ KBANK CNN)
1. **ตัดแท่งค้าง Volume = 0** (83 แถว, 75 แถวอยู่ปี 2024 = Test Fold 1): เป็นวันที่ Yahoo ไม่มีข้อมูลแล้วใส่ราคาปิดวันก่อนซ้ำ ทำให้มีวัน "ราคาไม่เปลี่ยน" ปลอม (Naive Majority ของ Task 2 Fold 1 จาก 65% เหลือ 50% หลังตัด) → `common/data.py: load_clean_ohlcv`
2. **Task 3 ใช้ราคาดิบ + floor:** label เดิมคิดจากราคาปรับปันผลด้วย `round` → เปลี่ยนเป็น `floor(Close_Raw)` จาก `data/KBANK_raw_close_2021_2026.csv` (`cnn/fetch_raw_prices.py`) เพราะ `np.round(x.5)` ปัดไปหาเลขคู่เสมอ
3. **Task 4 ใช้กติกา/ต้นทุน/metric ของ `task4_trading/run.py` เดิม** (import ตรง ๆ: กลยุทธ์ current / t1-only / t2-only / ploy-v2, ค่าคอม 0.168% ต่อขา + ครึ่ง tick 0.50 บาท, block bootstrap) และรันสัญญาณของโมเดลเดิมบนวันเดียวกันเพื่อเทียบตรง ๆ · ไม่หักภาษีขาย 0.11% ตามโปรเจกต์เดิม
4. **เพิ่ม p-value (binomial test)** ของ Task 2/3 เทียบ max(Naive, 50%)
5. เขียนข้อจำกัด Task 4 ให้ชัด: ซื้อขายที่ราคาปิดวัน t (สมมติส่งคำสั่งช่วง ATC ทัน), ไม่รวมภาษีขาย 0.11%, ไม่จำลอง board lot, ปันผลรวมใน return แต่ยังไม่หักภาษี 10%
6. selfcheck ของรูป `cwt` ใช้ `allclose(atol=1e-9)` แทนการเทียบเท่ากันเป๊ะ (FFT ต่างกันระดับ 1e-16 ได้ ไม่ใช่ leakage)

### ผลรอบจริง (KBANK, OOS 566 วัน, ค่าเฉลี่ย 3 fold, หลังแก้ 2026-10-11)

| Task | CNN | Naive | โมเดลเดิม* | สรุป |
|---|---|---|---|---|
| 1 RMSE (บาท) | 2.079 | 2.084 | 2.002 | ดีกว่า Naive เพียง 0.005 บาท (ถือว่าเท่ากัน) · Dir Acc 49.4% |
| 2 Accuracy | 50.9% | 52.1% | 57.5% | **ต่ำกว่า Naive** · Balanced Acc 50.5%, AUC 0.51, p-value ≥ 0.24 ทุก fold |
| 3 Accuracy | 50.9% | 49.7% | 49.4% | Balanced Acc 50.5%, AUC 0.49 = สุ่ม (control task: ไม่มีสัญญาณ leakage) |
| 4 ผลตอบแทนรวม (กติกา task4 เดิม) | t1-only +22.2% · t2-only +10.0% · current +5.2% · ploy-v2 −0.9% | Buy & Hold **+123.6%** | t1-only −31.1% · current −6.3% (วันเดียวกัน) | **ชนะโมเดลเดิม** (มีนัยเฉพาะ t1-only) แต่ **แพ้ Buy & Hold** ถือหุ้นแค่ 17–34% ของวัน |

\* โมเดลเดิมยังใช้ข้อมูลที่มีแท่งค้าง และ Task 3 เดิมใช้ราคาปรับปันผล จึงเทียบได้คร่าว ๆ

**อ่านผลอย่างไร (ตามตรง):** CNN บนรูปทุกแบบ **ไม่มีสัญญาณที่เชื่อถือได้** เหนือการสุ่ม/Naive ทั้ง 3 task ซึ่งสอดคล้องกับโมเดลเดิม (RandomForest/CatBoost ฯลฯ) ที่ก็ไม่มี edge เช่นกัน ตัวเลขแกว่งระหว่างการรัน (รอบทดสอบเร็วกับรอบจริงได้ผลต่างกันมาก เช่น Task 2 Fold 1 AUC 0.62 vs 0.63 แต่ Accuracy ต่างกัน) แสดงว่าข้อมูล ~1,300 รูปน้อยเกินไป ผล Fold เดียวอย่าใช้ตีความ
- ในรายงานควรเขียนว่า "ทดลองแล้วพบว่า CNN บนรูปไม่ดีกว่า baseline" พร้อมกราฟ filter/feature map อธิบายว่าโมเดลเรียนรู้อะไร ไม่ควรอ้างว่าทำนายได้

---

## 3. สิ่งที่ต้องทำต่อ 📋

### 3.1 งานที่ทำต่อได้เลย
- [x] ตรวจกราฟของ task1–4 ใน `kbank/<task>/plots/` (ตรวจดูแล้วครบทุกรูป รวม 20 กราฟ: Conv1 filters, Feature maps, Training curves, Model comparison, Actual vs Pred, Confusion Matrix, P(Up) Timeline, Yearly diagnostic, Equity curves)
- [x] เขียน `cnn/README.md` ใหม่ (**เขียนใหม่ครบถ้วนสมบูรณ์แล้ว**) อธิบายโครงสร้างระบบใหม่ (`common/` และ `kbank/task1-4`), สถาปัตยกรรม CNN, การแปลงรูป 4 แบบ, ผลเปรียบเทียบ Benchmark กับโมเดลเดิม, และการวิเคราะห์ทางวิชาการ
- [x] เทียบกับโมเดลเดิมของ KBANK (จาก README ของ task เดิม) และใส่ตารางเปรียบเทียบทุก task ใน `cnn/README.md` เรียบร้อย:

  | Task | 2D CNN (3 fold) | Naive Baseline | โมเดลเดิม (3 fold) | สรุป |
  |---|---|---|---|---|
  | Task 1 RMSE (บาท) | 1.963 ฿ | 1.969 ฿ | 2.002 ฿ | ดีกว่า Naive เพียง 0.006 ฿ (เสมอกัน) |
  | Task 2 Accuracy | 51.32% | 57.88% (Majority) | 57.47% (CatBoost/RF) | ต่ำกว่า Naive · Bal Acc 52.35%, AUC 0.54 |
  | Task 3 Accuracy | 48.69% | 41.79% (Majority) | 49.43% (CatBoost/RF) | Bal Acc 50.68%, AUC 0.49 = สุ่ม |
  | Task 4 Return | CNN-T1: +45.7% · CNN-T2: +33.7% | Buy & Hold: +123.6% | +6.9% ถึง +7.8% (T1) | แพ้ Buy & Hold ในตลาดกระทิง |

- [x] ย้าย venv ไปที่ถาวร `~/.venvs/cn340-cnn` (สร้างและติดตั้งเรียบร้อยด้วย Python 3.9 + PyTorch 2.2.2 + NumPy 1.26.4 พร้อมทดสอบการทำงานสำเร็จ)
- [x] กู้คืนไฟล์ .md สำคัญ 5 ไฟล์ (`ADVISOR_DEFENSE_AND_AUDIT_GUIDE.md`, `CN340_PROJECT_REPORT.md`, `MODELS_V2_PLAN.md`, `TASK4_PLAN.md`, `Update_SUMMARY.md`) ด้วย `git checkout HEAD` เรียบร้อย ไม่มีการลบไฟล์ค้างใน git status

### 3.2 ต้องให้คุณตัดสินใจ
1. **requirements:** รวม `requirements-cnn.txt` เข้า `requirements.txt` ไหม
   - ข้อเสนอ: แยกไว้ แล้วเพิ่มคอมเมนต์ใน `requirements.txt` ชี้มาที่ไฟล์นี้ เพราะ
     - GitHub Actions (`.github/workflows/daily_trading.yml`) ติดตั้ง `requirements.txt` ทุกวันทำการ วันละ 3 รอบ ถ้าใส่ torch (บน Linux ดึง CUDA มาด้วยหลาย GB) จะช้าทุกรอบ ทั้งที่ paper trading ไม่ได้ใช้ CNN
     - บน Mac Intel ใช้ torch ได้ถึงรุ่น 2.2.2 ซึ่งต้องใช้ Python ≤ 3.12 และ numpy < 2 แต่ `requirements.txt` ล็อก `numpy==2.5.2` ไว้ ติดตั้งร่วมกันไม่ได้
2. ~~**commit อะไรบ้าง**~~ ตัดสินแล้ว: ignore `cnn/*/images/*.npz` (สร้างใหม่ได้) · `*.pt` และ `logs/` ถูก ignore อยู่แล้ว
3. **ถามอาจารย์:** ใช้ label แบบ Next-Day (ทายวันถัดไป) ถูกไหม และรูปแบบ 2D (spectrogram / candlestick) ตรงกับที่อาจารย์ต้องการไหม
4. **ADVANC:** ทำเพิ่มเป็น `cnn/advanc/` ไหม

### 3.3 ทางเลือกปรับปรุง (ถ้ามีเวลา)
- 1D CNN บนตัวเลขตรง ๆ เป็นตัวเทียบ ดูว่าการแปลงเป็นรูปช่วยจริงไหม
- จูน hyperparameter ของ CNN (จำนวน filter, dropout, learning rate) บน Inner-Val
- CNN + LSTM
- ใช้ข้อมูลละเอียดกว่ารายวัน (intraday) ให้รูปมีรายละเอียดมากขึ้น

---

## 4. วิธีรัน

```bash
# ติดตั้งครั้งเดียว
/usr/bin/python3 -m venv ~/.venvs/cn340-cnn
~/.venvs/cn340-cnn/bin/pip install -r cnn/requirements-cnn.txt

# รันทั้งหมด (สร้างรูปถ้ายังไม่มี -> task1-3 พร้อมกัน -> task4) ใช้เวลาราว 7–10 นาที (วัดจริง 7.2 นาที, 3 seed)
~/.venvs/cn340-cnn/bin/python cnn/run_all.py

# หรือรันทีละ task
~/.venvs/cn340-cnn/bin/python cnn/kbank/task2_next_day_direction/run.py

# ทดสอบแบบเร็ว (epoch น้อย, seed เดียว) ใช้ตรวจว่าโค้ดไม่พัง
CNN_QUICK=1 ~/.venvs/cn340-cnn/bin/python cnn/kbank/task1_next_day_price/run.py
```

---

## 5. ข้อควรระวัง
- ข้อมูลรายวันมีแค่ ~1,227 รูป ถือว่าน้อยสำหรับ CNN จึงใช้โมเดลเล็ก + dropout + early stopping
- ห้ามสุ่มแบ่ง train/test: รูปของวันติดกันใช้ข้อมูลซ้อนกันเกือบทั้งหมด ต้องแบ่งตามเวลา (มี `common/splits.py` ทำให้แล้ว)
- Task 3 ใช้ราคาดิบ (`data/KBANK_raw_close_2021_2026.csv`) ถ้าข้อมูลหลักขยายช่วงวัน ต้องรัน `python3 cnn/fetch_raw_prices.py` ใหม่ด้วย
- ถ้าผลดีเกินจริง (เช่นทายขึ้น/ลงถูก 70%) ให้สงสัย data leakage ก่อน
