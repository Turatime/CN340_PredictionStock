# Task 1: ทายราคาปิดช่วง (ADVANC, สาย ML)

ทายวันละ 2 รอบ

| รอบ | รันตอนไหน | ส่งผลภายใน | ใช้ข้อมูลถึง | ทายอะไร | naive (ตัวเทียบ) |
|---|---|---|---|---|---|
| `morning` | ราว 09:15 ของวันที่ทาย | 09:30 | ราคาปิดเมื่อวาน + ตลาดโลกถึง 09:00 | ราคาปิดช่วงเช้า (ราคาสุดท้ายก่อน 12:30) ของวันนี้ | ราคาปิดเมื่อวาน (หักปันผลถ้าวันนี้ XD) |
| `afternoon` | ราว 12:46 | 13:00 | ราคาปิดช่วงเช้าวันนี้ + ตลาดโลกถึง 12:30 | ราคาปิดทางการ (รวม ATC) ของวันนี้ | ราคาปิดช่วงเช้าวันนี้ |

รอบบ่ายรันได้เร็วสุดราว 12:46 เพราะข้อมูลฟรีของ TradingView ช้า 15 นาที

โฟลเดอร์ `../task1_price/` คืองานเดิมที่ทายราคาอีก 15 นาที ซึ่งไม่ตรงกับ flow นี้ งานนี้เอาโค้ด feature selection, จูน, โมเดล และชุดตรวจจากที่นั่นมาใช้ต่อ

## ข้อมูล (`data/` ที่ root ของ repo)

ดึงด้วย `scripts/fetch_intraday.py` (TradingView websocket)

| ไฟล์ | ย้อนหลังถึง | ใช้ทำอะไร |
|---|---|---|
| `ADVANC_1h.csv` | 2024-01-02 (684 วัน) | ตารางรายวัน (ราคาเปิด, ปิดเช้า, ปิดวัน, สูง-ต่ำ, volume) และ target |
| `ADVANC_30m.csv`, `_15m`, `_5m`, `_1m` | 2025-01-02 (440 วัน), 2025-12-01 (218 วัน), 80 วัน, 20 วัน | feature กลุ่ม `detail` ที่ขึ้นกับความถี่ |
| `SET50_1h.csv` | 2024-01 | feature กลุ่ม `market` |
| `SPX_1h.csv`, `NI225_1h.csv`, `HSI_1h.csv` | 2024-01 | feature กลุ่ม `world` |
| `dividends.csv` | 2024-02 | วัน XD และเงินปันผล (stockanalysis.com) |

- 10m ใช้ไม่ได้ เพราะ TradingView ฟรีไม่ให้ความถี่ที่ไม่ใช่มาตรฐาน (`custom_resolution`)
- แท่ง 12:00 ของ 1h ให้ราคาปิดช่วงเช้าตรงกับข้อมูล 5m ทั้ง 80 วัน แท่งสุดท้ายของวันรวม ATC ไว้แล้ว ตรงกับ 5m 79 จาก 80 วัน
- ปันผล: ราคาก่อนวัน XD ถูกปรับลงด้วยตัวคูณ (1 - ปันผล / ราคาปิดก่อน XD) ก่อนสร้าง feature วัน XD จึงไม่ดูเหมือนราคาร่วง (เช่น 2026-02-27 ราคาลง 23 บาทเพราะปันผล 27.41 บาท) ADVANC ขึ้น XD ช่วง ก.พ. และ ส.ค. จึงไม่มี XD ในสัปดาห์ 9-13 พ.ย. 2026

## Feature (`features/build.py`)

ผลตอบแทนทุกตัวคิดเป็น bps (1 bps = 0.01%) แบ่งเป็น 4 กลุ่มเพื่อเปิดปิดตอนเปรียบเทียบ

| กลุ่ม | รอบเช้า | รอบบ่าย |
|---|---|---|
| `base` | ประวัติถึงราคาปิดเมื่อวาน: `ret_1d`, `ret_5d`, `ret_20d`, `morn_ret`, `aft_ret`, `gap`, `range_1d`, `close_loc`, `vol_ratio`, `vola_20`, `rsi_14`, `ma_dist_5`, `ma_dist_20`, `dist_high_20`, `dow` | ประวัติเดียวกันของเมื่อวาน (ขึ้นต้น `h_`) + ช่วงเช้าวันนี้: `gap_today`, `morn_ret_today`, `morn_oc`, `morn_range`, `morn_loc`, `morn_vol_ratio` |
| `detail` (ขึ้นกับความถี่) | `d_vwap_dist`, `d_rv`, `pre_close_ret` (ATC เทียบราคา 16:30), `d_last30_ret` | `last_bar_ret`, `last30_ret`, `first_hour_ret`, `m_vwap_dist`, `m_rv` |
| `market` (SET50) | `mkt_ret_1d`, `mkt_ret_5d`, `mkt_aft_ret`, `rel_ret_1d` | `mkt_morn_ret_today`, `mkt_morn_oc`, `mkt_last30_ret`, `rel_morn` |
| `world` | `spx_ovn`, `nk_ovn` (ตั้งแต่ปิดตลาดไทยเมื่อวานถึง 09:00) | `spx_since`, `nk_since`, `hsi_since` (ตั้งแต่ปิดตลาดไทยเมื่อวานถึง 12:30) |

target คือผลตอบแทนจากราคาฐาน (ราคาที่ naive ใช้) ไปถึงราคาเป้าหมาย แปลงกลับเป็นบาทตอนวัดผล

## วิธีทำ (`pipeline.py`)

1. แบ่งตามเวลา: 60 วันทำการล่าสุดเป็น test (31 ก.ค.-28 ต.ค. 2026), 60 วันก่อนหน้าเป็น val (30 เม.ย.-30 ก.ค.) ที่เหลือเป็น train วัน test และ val นับจากข้อมูล 1h ทุกความถี่จึงถูกวัดบนวันเดียวกัน ความถี่ที่ข้อมูลสั้นกว่าจะมี train น้อยกว่า
2. เลือก feature แบบ forward และ backward ด้วย CV 3 fold เรียงตามวันภายใน train ตัวประเมินคือ HistGB ที่ปรับ `min_samples_leaf` ตามขนาดข้อมูล (ค่าคงที่ 50 แบบงาน 15 นาทีทำให้ fold เล็กแตกกิ่งไม่ได้)
3. จูน Ridge, RandomForest, HistGB และ ANN ด้วย grid search ตามกฎ one-standard-error
4. fit บน train แล้วเลือกโมเดลที่ RMSE บน val ต่ำสุด จากนั้น fit ใหม่บน train + val แล้วทาย test ครั้งเดียว
5. Diebold-Mariano test (แก้ตัวเล็กตาม Harvey, Leybourne, Newbold 1997) ดูว่าชนะ naive จริงหรือบังเอิญ และวัดอัตราทายถูกเป๊ะหลังปัดลงช่องราคาของ SET (`evaluation/extra.py`)
6. ชุดตรวจ L1-L5, N1, O1, S1 L1 สร้าง feature ใหม่จากแท่งที่มีอยู่จริง ณ เวลาทาย (09:00 / 12:30) แล้วเทียบว่าตรงกัน

## เลือกความถี่และกลุ่ม feature (`compare.py`)

ผลเต็มอยู่ใน `results/compare/COMPARE.md` และกราฟ `study_A.png`, `study_B.png`

- **Study A** (test 20 วัน): ทุกความถี่ ใช้ทุกกลุ่ม 1m รันไม่ได้เพราะข้อมูลมีแค่ 20 วัน ไม่พอแม้แต่ val
- **Study B** (test 60 วัน): 15m, 30m, 1h ใช้ทุกกลุ่ม และ 1h เพิ่มทีละกลุ่มจาก `base` เพื่อดูว่าแต่ละกลุ่มช่วยแค่ไหน
- ตัวที่เลือกคือ RMSE บน val ต่ำสุดใน study B ไม่ได้ดูจาก test

<!-- AUTO:COMPARE:START -->
อัตราส่วน RMSE บน test เทียบ naive (ต่ำกว่า 1 = ดีกว่า) ในวงเล็บคือ DM p

| setting (study B) | เช้า | บ่าย |
|---|---|---|
| 15m ทุกกลุ่ม | 1.022 (0.78) | 1.007 (0.99) |
| 30m ทุกกลุ่ม | 1.010 (0.68) | **0.933 (0.14)** ← เลือกบน val |
| 1h ทุกกลุ่ม | 1.013 (0.70) | 0.980 (0.006) |
| 1h base | 1.015 (0.72) | 0.979 (0.007) |
| 1h base+detail | 1.009 (0.57) ← เลือกบน val | 0.962 (0.06) |
| 1h base+market | 1.010 (0.64) | 1.001 (0.94) |
| 1h base+world | 1.013 (0.71) | 0.997 (0.02) |
<!-- AUTO:COMPARE:END -->

**ความถี่:** 1m และ 5m มีข้อมูลน้อยเกินไป (5m train ได้แค่ 41 วัน) 15m แพ้ naive ทั้งสองรอบ 30m ดีสุดในรอบบ่ายทั้ง study A (0.97) และ B (0.93) เพราะได้ feature ช่วงท้ายเช้าที่ละเอียดกว่า 1h (`last30_ret`, `m_rv`) และยังมีข้อมูล train 318 วัน

**กลุ่ม feature:** `detail` ช่วยมากที่สุด ส่วน `market` (SET50) และ `world` แทบไม่ช่วย ทั้งสองรอบ ค่า correlation ของผลตอบแทน S&P 500 และ Nikkei ข้ามคืนกับราคาเช้าของ ADVANC มีแค่ 0.07-0.14 และกลับเครื่องหมายใน 120 วันล่าสุด

**รอบเช้า:** ไม่มี setting ไหนชนะ naive บน test เลย ทั้ง study A และ B และทุกโมเดลของรอบเช้าไม่ผ่าน O1 (เก่งบน train แต่ไม่เก่งบน val) ตัวที่เลือกบน val (1h base+detail RandomForest) ชนะ naive บน val 1.7% แต่แพ้บน test 0.9% ตัวทายจริงจึงส่ง naive ในรอบเช้า (`SEND_NAIVE` ใน `config.py`) การตัดสินใจนี้ใช้ผล test ด้วย แต่ naive ไม่มีพารามิเตอร์ให้ fit จึงไม่มีอะไร overfit กับ test

**รอบบ่าย:** 30m ทุกกลุ่ม HistGB ชนะ naive 6.7% บน test แต่ DM p = 0.14 ยังไม่มีนัยสำคัญที่ 60 วัน ส่วน 1h base Ridge ชนะแค่ 2% แต่สม่ำเสมอกว่า (p = 0.007) ทุก setting ชนะ naive บน val แค่ 0-2% ผลบน test จึงอาจดีกว่าที่จะเจอจริง HistGB ที่ถูกเลือกยัง overfit (train +13% / val +2%)

หมายเหตุ: ใน COMPARE.md 1h base+detail รอบบ่ายไม่ผ่าน L1 สาเหตุคือค่าทศนิยม (2.2e-12 กับ 0 bps จากตัวคูณปันผล) ไม่ใช่ข้อมูลรั่ว ได้แก้ tolerance ของ L1 เป็น 1e-6 bps แล้ว

## ผลของ setting ที่เลือก (`run.py`)

ตัวเลขเต็มอยู่ใน `results/SUMMARY.md` และแยกตามรอบใน `results/morning/` กับ `results/afternoon/`

<!-- AUTO:RESULTS:START -->
| รอบ | setting | โมเดลที่เลือก (บน val) | test RMSE | naive | เทียบ naive | DM p | ทายถูกเป๊ะ (โมเดล / naive) | ส่งจริง |
|---|---|---|---|---|---|---|---|---|
| morning | 1h, base+detail | RandomForest (depth 3, leaf 50) | 2.995 | 2.970 | +0.8% (แย่กว่า) | 0.570 | 10.0% / 8.3% | naive |
| afternoon | 30m, ทุกกลุ่ม | HistGB (depth 2, lr 0.02, leaf 50) | 1.514 | 1.623 | -6.7% (ดีกว่า) | 0.140 | 26.7% / 18.3% | model |
<!-- AUTO:RESULTS:END -->

**ทายถูกเป๊ะ:** หลังปัดราคาลงช่องราคา ทายตรงราคาจริงได้แค่ราว 10-25% ของวัน (ช่องราคาของ ADVANC คือ 1 บาท แต่ราคาขยับเฉลี่ยวันละ 1-3 บาท) จึงควรวัดผลด้วย RMSE และ MAE เป็นหลัก

## รัน

```bash
~/.venvs/cn340-cnn/bin/python scripts/fetch_intraday.py --tickers ADVANC SET:SET50 SP:SPX TVC:NI225 TVC:HSI --intervals 1h   # อัปเดตข้อมูล
~/.venvs/cn340-cnn/bin/python scripts/fetch_intraday.py --tickers ADVANC --intervals 30m
~/.venvs/cn340-cnn/bin/python -m advanc.ml.task1_session.compare --jobs 4   # เปรียบเทียบ ~1.5 ชั่วโมง
~/.venvs/cn340-cnn/bin/python -m advanc.ml.task1_session.run               # setting ที่เลือก ~30 นาที
~/.venvs/cn340-cnn/bin/python -m advanc.ml.task1_session.run --fast        # ตรวจโค้ดแบบเร็ว
```

`results/<round>/chosen_model.json` เก็บความถี่, กลุ่ม feature, โมเดล, พารามิเตอร์, feature ที่เลือก และ `send` (model หรือ naive) ตัวทายจริงรายวันจะอ่านไฟล์นี้

## ยังไม่ได้ทำ

- ตัวรันจริงทุกวัน (09:15 และ 12:46) ที่ fit ใหม่ด้วยข้อมูลล่าสุด บันทึกลง Supabase และไฟล์ CSV สำรอง แล้วแสดงบนเว็บ ตั้งใจลองจริง 2-6 พ.ย. ก่อนสัปดาห์ที่วัดผล 9-13 พ.ย. 2026
- Supabase ต้องเพิ่ม horizon `morning_close` / `afternoon_close` ในตาราง `predictions`
