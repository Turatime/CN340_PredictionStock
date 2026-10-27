# Features ของ Task 1 (ADVANC ทายราคาอีก 15 นาที)

ทุก feature คำนวณ ณ เวลาที่แท่งปิด (t) และใช้แค่แท่งที่ปิดไปแล้วตอน t เท่านั้น (เช็กอัตโนมัติด้วย L1 ใน `results/<interval>/checks.md`: สุ่มแถวมาสร้าง feature ใหม่จากข้อมูลที่ตัดทิ้งหลัง t แล้วต้องได้ค่าเท่าเดิม)

ช่วงย้อนหลังเขียนเป็น "นาที" แล้วแปลงเป็นจำนวนแท่ง (`config.bars`) ดังนั้น `ret_15m` บนข้อมูล 1m คือย้อน 15 แท่ง บนข้อมูล 5m คือย้อน 3 แท่ง ความหมายเหมือนกัน ยกเว้น `ret_1bar` และ `rsi_14` ที่นับเป็นแท่ง (1m = 1 และ 14 นาที, 5m = 5 และ 70 นาที)

ไม่ใช่ทุกตัวในไฟล์นี้ถูกใช้จริง ตัวที่โมเดลใช้คือตัวที่ forward/backward selection เลือก ดูได้ใน `results/<interval>/selected_features.json` และรูป `results/<interval>/figures/feature_selection.png`

## Feature หลัก (22 ตัว, `features/build.py`)

| Feature | คืออะไร (สูตร) | เอามาช่วยดูอะไร | มาจากไหน / อ้างอิง |
|---|---|---|---|
| `ret_1bar` | log(close_t / close_t-1) ผลตอบแทนแท่งล่าสุด | ราคาเพิ่งเด้งขึ้นหรือลง ราคาซื้อขายล่าสุดสลับระหว่างราคาเสนอซื้อกับเสนอขาย (bid-ask bounce) แท่งที่ขึ้นมักตามด้วยแท่งที่ลง | Roll (1984) "A Simple Implicit Measure of the Effective Bid-Ask Spread", *Journal of Finance* 39(4) |
| `ret_15m` `ret_30m` `ret_60m` | log(close_t / close ย้อน 15/30/60 นาที) | แรงส่ง (momentum) หรือการเด้งกลับ (reversal) ระยะสั้น | Jegadeesh (1990) "Evidence of Predictable Behavior of Security Returns", *JF* 45(3); Heston, Korajczyk, Sadka (2010) "Intraday Patterns in the Cross-section of Stock Returns", *JF* 65(4) |
| `rv_15m` `rv_60m` | ส่วนเบี่ยงเบนมาตรฐานของผลตอบแทนรายแท่งใน 15/60 นาที (realized volatility) | ตอนนี้ตลาดเหวี่ยงแค่ไหน ถ้าเหวี่ยงมาก ราคา 15 นาทีข้างหน้าก็ห่างจากตอนนี้ได้มาก | Andersen, Bollerslev (1998) "Answering the Skeptics", *International Economic Review* 39(4); Andersen, Bollerslev, Diebold, Labys (2003) *Econometrica* 71(2) |
| `hl_range_15m` | (สูงสุด − ต่ำสุดใน 15 นาที) / close | ความกว้างของกรอบราคา ใช้ high/low ซึ่งบอกความผันผวนได้ดีกว่าใช้ close อย่างเดียว | Parkinson (1980) "The Extreme Value Method for Estimating the Variance of the Rate of Return", *Journal of Business* 53(1) |
| `close_loc_15m` | (close − ต่ำสุด15) / (สูงสุด15 − ต่ำสุด15) ค่า 0-1 (กรอบแบนให้ 0.5) | ราคาปิดอยู่ขอบบนหรือขอบล่างของกรอบล่าสุด (Stochastic %K) | George Lane; อธิบายใน Murphy (1999) *Technical Analysis of the Financial Markets*, ch. 10 |
| `rsi_14` | RSI ของ Wilder 14 แท่ง (0-100) | ซื้อมากเกิน/ขายมากเกินระยะสั้น | Wilder (1978) *New Concepts in Technical Trading Systems* |
| `sma_gap_15m` `sma_gap_60m` | close / ค่าเฉลี่ยเคลื่อนที่ 15/60 นาที − 1 | ราคาห่างจากค่าเฉลี่ยแค่ไหน ใช้ดูว่ามีแนวโน้มจะกลับเข้าหาค่าเฉลี่ยไหม | Brock, Lakonishok, LeBaron (1992) "Simple Technical Trading Rules and the Stochastic Properties of Stock Returns", *JF* 47(5) |
| `vwap_gap` | log(close / VWAP ของวันนี้จนถึง t) | ราคาตอนนี้แพงหรือถูกกว่าราคาเฉลี่ยถ่วงปริมาณของวัน (ราคาอ้างอิงที่สถาบันใช้) | Berkowitz, Logue, Noser (1988) "The Total Cost of Transactions on the NYSE", *JF* 43(1); Madhavan (2002) "VWAP Strategies", *Trading* 2002(1) |
| `vol_rel_15m` | log((ปริมาณ 15 นาที + 1) / (ปริมาณเฉลี่ยต่อ 15 นาทีในชั่วโมงล่าสุด + 1)) | ช่วงนี้ซื้อขายคึกกว่าปกติไหม ปริมาณสูงมักมากับการขยับของราคา | Karpoff (1987) "The Relation between Price Changes and Trading Volume: A Survey", *JFQA* 22(1); Gervais, Kaniel, Mingelgrin (2001) "The High-Volume Return Premium", *JF* 56(3) |
| `signed_vol_15m` | Σ sign(ผลตอบแทนแท่ง) × ปริมาณ / Σ ปริมาณ ใน 15 นาที (−1 ถึง 1) | ฝั่งซื้อหรือฝั่งขายคุมตลาด (ประมาณจากทิศราคาแบบ tick rule เพราะไม่มีข้อมูล order book) | Lee, Ready (1991) "Inferring Trade Direction from Intraday Data", *JF* 46(2); Chordia, Subrahmanyam (2004) "Order Imbalance and Individual Stock Returns", *JFE* 72(3) |
| `zero_vol_frac_15m` | สัดส่วนแท่งที่ไม่มีการซื้อขายใน 15 นาที | สภาพคล่อง ช่วงเงียบราคาไม่ค่อยขยับ (บน 5m ค่าเป็น 0 ตลอดจึงถูกตัดทิ้งอัตโนมัติ) | Lesmond, Ogden, Trzcinka (1999) "A New Estimate of Transaction Costs", *RFS* 12(5) |
| `day_ret` | log(close / ราคาเปิดวันนี้) | วันนี้ขึ้นหรือลงมาแล้วเท่าไร | Gao, Han, Li, Zhou (2018) "Market Intraday Momentum", *JFE* 129(2); Ghosh, Neufeld, Sahoo (2022) *Finance Research Letters* 46 (ใช้ในแผน `docs/superpowers/plans/2026-10-27-intraday-1m.md`) |
| `gap` | log(ราคาเปิดวันนี้ / ราคาปิดเมื่อวาน) | ข่าวช่วงกลางคืน | Lou, Polk, Skouras (2019) "A Tug of War: Overnight versus Intraday Expected Returns", *JFE* 134(1) |
| `dist_day_high` `dist_day_low` | log(close / สูงสุดของวันถึงตอนนี้), log(close / ต่ำสุดของวันถึงตอนนี้) | ราคาใกล้จุดสูงสุด/ต่ำสุดของวันแค่ไหน นักลงทุนมักใช้จุดนี้เป็นจุดอ้างอิง | George, Hwang (2004) "The 52-Week High and Momentum Investing", *JF* 59(5) (แนวคิดเดียวกันแต่ย่อเป็นกรอบวัน) |
| `prev_day_ret` | log(ปิดเมื่อวาน / เปิดเมื่อวาน) | เมื่อวานเป็นวันขึ้นหรือลง | Ghosh, Neufeld, Sahoo (2022) |
| `tod` | เวลาที่ผ่านไปในวันซื้อขาย 0-1 (เช้า 0-0.5, บ่าย 0.5-1) | ช่วงเปิดตลาดกับก่อนปิดตลาดราคาเหวี่ยงต่างกับกลางวัน (กราฟรูปตัว U) | Wood, McInish, Ord (1985) "An Investigation of Transactions Data for NYSE Stocks", *JF* 40(3); Admati, Pfleiderer (1988) "A Theory of Intraday Patterns", *RFS* 1(1) |
| `is_afternoon` | 1 ถ้าเป็นช่วงบ่าย | เช้ากับบ่ายของ SET พฤติกรรมไม่เหมือนกัน | ข้อมูลจริง (ช่วงพักเที่ยง 12:30-14:00) |

แนวคิดรวมของ feature แบบ rolling + เวลาในวัน ยืมจาก Kaggle "Optiver – Trading at the Close" (https://www.kaggle.com/competitions/optiver-trading-at-the-close) ตามแผน `docs/superpowers/plans/2026-10-27-intraday-1m.md` หัวข้อ 2 แต่เราไม่มีข้อมูล order book จึงใช้ได้แค่ OHLCV

## Feature ข้ามความถี่ (`features/cross.py`, ใช้ในการทดลองสุดท้ายเท่านั้น)

ต่อด้วย as-of join ตามเวลาปิดแท่ง แถวที่เวลา T เห็นแค่แท่งของอีกความถี่ที่ปิดแล้ว ณ T (เช็กด้วย L1b แบบเดียวกับ L1)

| Feature | คืออะไร | เอามาช่วยดูอะไร | มาจากไหน |
|---|---|---|---|
| `x5_ret_1bar` | ผลตอบแทนแท่ง 5 นาทีล่าสุดที่ปิดแล้ว | แรงส่ง 5 นาทีที่มองจากแท่งใหญ่กว่า | ข้อมูล 5m |
| `x5_rv_60m` | realized vol จากแท่ง 5 นาที 12 แท่ง | ความผันผวนที่ไม่ปนสัญญาณรบกวนระดับนาที | Andersen et al. (2003): ความถี่สูงเกินไปมี microstructure noise |
| `x5_ret_1d` `x5_ret_5d` | ผลตอบแทนย้อน 1 วัน / 5 วันทำการ (60 / 300 แท่ง 5 นาที) | แนวโน้มระยะยาวที่ข้อมูล 1m (มีแค่ 18 วัน) ให้ไม่ได้ | คำแนะนำอาจารย์ 27 ต.ค. "เอาพฤติกรรมระยะยาวมาเป็นฐาน" (แผน 1m หัวข้อ 7) |
| `x5_rv_5d` | realized vol 5 วัน | ระดับความผันผวนปกติของช่วงนี้ | เหมือนข้างบน |
| `x5_dist_5d_high` | log(close / สูงสุด 5 วัน) | ราคาห่างจากจุดสูงสุดรายสัปดาห์แค่ไหน | George, Hwang (2004) |
| `x1_ret_1bar` | ผลตอบแทน 1 นาทีล่าสุด | สิ่งที่เพิ่งเกิดในนาทีสุดท้ายของแท่ง 5 นาที | ข้อมูล 1m |
| `x1_rv_5m` `x1_rv_15m` | realized vol จาก return 1 นาที | ความผันผวนภายในแท่ง 5 นาทีที่แท่ง 5 นาทีมองไม่เห็น | Andersen et al. (2003) |
| `x1_zero_vol_frac_15m` | สัดส่วนนาทีที่ไม่มีการซื้อขายใน 15 นาที | สภาพคล่องระดับนาที | Lesmond et al. (1999) |
| `x1_close_loc_5m` | ตำแหน่งของราคาปิดในกรอบ 5 นาทีล่าสุด (จาก 1m) | ปิดแท่งที่ขอบบนหรือขอบล่าง | Stochastic %K |
| `x1_signed_vol_5m` | tick-rule order imbalance จาก 1m ใน 5 นาที | ฝั่งซื้อ/ขายในแท่งล่าสุด | Lee, Ready (1991) |

## Target

`y_ret_bps` = (close ที่ t+15 / close ที่ t − 1) × 10,000 โมเดลเทรนบนตัวนี้ แล้วแปลงกลับเป็นราคา `close_t × (1 + pred / 10,000)` ก่อนวัด RMSE เป็นบาท ใช้ผลตอบแทนแทนราคาตรงๆ เพราะราคาเปลี่ยนระดับไปตามเวลา (328-387 บาท) แต่ผลตอบแทนอยู่ในช่วงเดิม โมเดลที่เทรนบนราคาจะเรียนระดับราคาของช่วง train แทน
