# ADVANC ML Task 1: ทายราคาอีก 15 นาที

## โจทย์

ทุกครั้งที่แท่งราคาปิด (ทุกแท่งในช่วงเช้า 10:00-12:30 และบ่าย 14:00-16:30) ทายราคาปิด ณ อีก 15 นาทีข้างหน้า ราคาเป้าหมายต้องอยู่ในช่วงเดียวกันของวันเดียวกัน แท่งท้ายช่วงที่มองไปไม่ถึง 15 นาทีจึงไม่มี label (ไม่ถือข้ามพักเที่ยงหรือข้ามคืน)

| | 1m | 5m |
|---|---|---|
| ไฟล์ | `data/ADVANC_1m.csv` | `data/ADVANC_5m.csv` |
| วันที่ใช้ได้ | 17 วัน (2026-09-29 ถึง 2026-10-26) | 79 วัน (2026-06-30 ถึง 2026-10-26) |
| จุดทายต่อวัน | 270 (ทุก 1 นาที) | 54 (ทุก 5 นาที) |
| 15 นาที = | 15 แท่ง | 3 แท่ง |

วันแรกของแต่ละไฟล์หายไปเพราะยังไม่มีราคาปิดเมื่อวาน (ใช้ทำ `gap` กับ `prev_day_ret`)

นาทีที่ไม่มีการซื้อขาย CSV จะไม่มีแถว จึงสร้างตารางช่วงเวลาครบทุกช่อง (`data/loader.py: to_session_grid`) แล้วเติมราคาล่าสุดกับ volume 0 ไม่งั้น "15 แถวข้างหน้า" จะไม่ใช่ 15 นาที (1m มีช่องว่างแบบนี้ 3.2%, 5m ไม่มีเลย)

## การแบ่งข้อมูล

แบ่งเป็นวันทั้งวันตามลำดับเวลา (`data/splits.py`) ใช้วัน val และ test ชุดเดียวกันทั้ง 1m และ 5m จึงเทียบกันได้ตรงๆ

| ชุด | วัน | ใช้ทำอะไร |
|---|---|---|
| train | ทุกวันก่อน val (1m 9 วัน, 5m 71 วัน) | feature selection, จูน, เทรน |
| val | 2026-10-12, 14, 15, 19 | เลือกโมเดล, เลือกความถี่หลัก |
| test | 2026-10-20, 21, 22, 26 | วัดผลครั้งเดียวตอนท้าย |

ข้างใน train แบ่งต่อเป็น 3 fold เรียงตามวัน (fit บนก้อนวันแรกๆ วัดบนก้อนถัดไป) สำหรับ feature selection และการจูน label ไม่ข้ามวัน และแบ่งเป็นวันทั้งวัน label จึงไม่ซ้อนกันข้ามชุด (ไม่ต้อง purge/embargo)

## Metric และ baseline

- **Metric หลัก: RMSE เป็นบาท** ของราคาที่ทาย (โมเดลทายผลตอบแทนเป็น bps แล้วแปลงกลับเป็นราคา) รายงาน MAE และ direction accuracy (ไม่นับแถวที่ราคาเท่าเดิม) ไว้ประกอบ
- **naive:** ราคาอีก 15 นาที = ราคาตอนนี้ (random walk) เป็นตัวเทียบมาตรฐานของราคาสินทรัพย์ เพราะตามทฤษฎีตลาดมีประสิทธิภาพ (Fama 1970, "Efficient Capital Markets", *Journal of Finance* 25(2)) การเปลี่ยนแปลงของราคาทายไม่ได้ และ Meese, Rogoff (1983) "Empirical Exchange Rate Models of the Seventies", *Journal of International Economics* 14 พบว่าโมเดลส่วนใหญ่แพ้ตัวนี้นอกช่วงเทรน Hyndman, Athanasopoulos *Forecasting: Principles and Practice* (3rd ed.) หัวข้อ 5.2 ก็แนะนำให้ใช้เป็น benchmark
- **drift:** ราคาตอนนี้ × (1 + ผลตอบแทน 15 นาทีเฉลี่ยของชุดเทรน) วิธี drift ใน FPP3 หัวข้อเดียวกัน ประมาณค่าจาก train เท่านั้น
- คอลัมน์ `test_vs_naive` = RMSE โมเดล / RMSE naive ต่ำกว่า 1 = ชนะ naive (แนวคิดเดียวกับ relative error ใน Hyndman, Koehler (2006) "Another Look at Measures of Forecast Accuracy", *International Journal of Forecasting* 22(4))

## โมเดล

เอามาจาก `origin/main:task1_price/models/model_factory.py` (ANN, XGBoost, CatBoost, RandomForest, SVM, Ridge) เลือก 4 ตัว:

| โมเดล | ทำไม |
|---|---|
| **ANN** (`MLPRegressor`) | ต้องมีตามโจทย์ |
| **RandomForest** | โมเดลต้นไม้แบบ bagging จาก branch เดิม |
| **HistGradientBoosting** | ใช้แทน XGBoost/CatBoost (แผนกำหนดให้ใช้ scikit-learn อย่างเดียว เพราะผลรอบก่อนเปลี่ยนตามเวอร์ชัน xgboost) |
| **Ridge** | โมเดลเชิงเส้นไว้เทียบว่าโมเดลที่ซับซ้อนกว่าได้อะไรเพิ่ม |

ค่าที่จูนและเหตุผลของแต่ละเลขอยู่ใน `tuning/README.md`

## ขั้นตอน (`pipeline.py`, เรียกจาก `run.py`)

1. สร้างตาราง: ตารางช่วงเวลา → target (`data/targets.py`) → 22 feature (`features/build.py`, อธิบายใน `features/README.md`)
2. ตัด feature ที่มีค่าคงที่ใน train ทิ้ง (`zero_vol_frac_15m` บน 5m เพราะแท่ง 5 นาทีมีการซื้อขายทุกแท่ง)
3. **Feature selection ทั้ง forward และ backward** (`selection/sfs.py`) ให้คะแนนแต่ละชุด feature ด้วย RMSE เฉลี่ย 3 fold ใน train ด้วย HistGB ขนาดเล็ก forward เริ่มจากว่างแล้วเติมทีละตัว backward เริ่มจากครบแล้วตัดทีละตัว แต่ละทางเลือกจุดที่ RMSE ต่ำสุด แล้วใช้ทางที่ได้ RMSE ต่ำกว่า รูป: `results/<interval>/figures/feature_selection.png`
4. จูนทั้ง 4 โมเดลบน 3 fold ใน train (`tuning/search.py`)
5. Fit บน train ทั้งหมด → วัด val → เลือกโมเดลที่ RMSE บน val ต่ำสุด
6. Fit ใหม่บน train + val → ทาย test ครั้งเดียว
7. ตรวจ leakage, normalization, overfitting (`evaluation/checks.py`) → `results/<interval>/checks.md`
8. วาดรูป (`visualization/plots.py`)
9. เทียบ 1m กับ 5m บน timestamp ที่ทั้งคู่ทาย (ทุก 5 นาที) เลือกความถี่หลักจาก **val** (ไม่ดู test ตอนเลือก)
10. เอาอีกความถี่มาเป็น feature ของความถี่หลัก (`features/cross.py`) แล้วเทียบ ไม่ใส่ / ใส่ทั้งหมด / ใส่เฉพาะที่ forward selection เลือก

## การตรวจ data leakage, normalization และ overfitting

| รหัส | ตรวจอะไร | ตรวจยังไง |
|---|---|---|
| L1 | feature ใช้ข้อมูลอนาคตไหม | สุ่ม 25 แถว ตัดข้อมูลดิบหลังเวลาที่ทายทิ้ง สร้าง feature ใหม่ ต้องได้ค่าเท่าเดิมทุกตัว |
| L1b | feature ข้ามความถี่ใช้ข้อมูลอนาคตไหม | แบบเดียวกับ L1 กับข้อมูลอีกความถี่ |
| L2 | target ข้ามพักเที่ยง/ข้ามคืนไหม | target ต้องห่าง 15 นาทีพอดี วันเดียวกัน ช่วงเดียวกัน |
| L3 | train/val/test ทับกันไหม | วันไม่ซ้ำกัน และเรียง train < val < test |
| L4 | feature selection/จูนแอบเห็น val/test ไหม | วันที่ใช้ทั้งสองขั้นต้องอยู่ใน train ทั้งหมด |
| L5 | มี feature ที่แทบเป็น target ไหม | \|corr\| กับ target บน train ต้องไม่เกิน 0.5 |
| N1 | normalization | StandardScaler อยู่ใน pipeline ของ Ridge/ANN จึง fit เฉพาะแถว train เช็กว่า mean/scale ของ scaler เท่ากับค่าของ train และดูค่าเฉลี่ยหลัง scale ของ val/test ว่าเลื่อนไปแค่ไหน ต้นไม้ไม่ต้อง scale เพราะตัดตาม threshold รูป: `figures/normalization.png` |
| O1 | overfitting | เทียบ skill = 1 − RMSE โมเดล / RMSE naive บน train กับบน val ถ้า train ชนะ naive มากกว่า val เกิน 10 จุด หรือ val แพ้ naive = overfit ไม่เทียบ RMSE train/val ตรงๆ เพราะวัน val ผันผวนกว่า train เอง (naive ก็แย่ลงด้วย) รูป: `figures/overfitting_train_val_test.png`, `learning_curve.png`, `validation_curves.png` |

## ผลล่าสุด

ส่วนนี้ `run.py` เขียนใหม่ทุกครั้งที่รัน

<!-- AUTO:RESULTS:START -->
### 1m

Split: train 2026-09-29 to 2026-10-09 (9 days) | val 2026-10-12 to 2026-10-19 (4 days) | test 2026-10-20 to 2026-10-26 (4 days)

Features (6, chosen by backward selection): `ret_1bar`, `ret_15m`, `rsi_14`, `signed_vol_15m`, `gap`, `prev_day_ret`

| model | train_rmse | val_rmse | test_rmse | test_mae | test_dir_acc | test_vs_naive |
|---|---|---|---|---|---|---|
| Ridge | 0.7708 | 0.8837 | 0.8264 | 0.6127 | 0.8609 | 0.9364 |
| RandomForest | 0.7132 | 0.8516 | 0.7650 | 0.6314 | 0.8713 | 0.8670 |
| HistGB | 0.6781 | 0.8497 | 0.7665 | 0.6278 | 0.8730 | 0.8686 |
| ANN | 0.7209 | 0.8510 | 0.7757 | 0.6217 | 0.8574 | 0.8790 |
| naive | 0.8150 | 0.9220 | 0.8824 | 0.6102 | nan | 1.0000 |
| drift | 0.8148 | 0.9226 | 0.8823 | 0.6109 | 0.5478 | 0.9998 |

Picked on val: **HistGB**. Checks: L1 pass, L2 pass, L3 pass, L4 pass, L5 pass, N1 pass, O1 pass

### 5m

Split: train 2026-06-30 to 2026-10-09 (71 days) | val 2026-10-12 to 2026-10-19 (4 days) | test 2026-10-20 to 2026-10-26 (4 days)

Features (8, chosen by forward selection): `close_loc_15m`, `signed_vol_15m`, `day_ret`, `vol_rel_15m`, `ret_15m`, `rsi_14`, `is_afternoon`, `ret_60m`

| model | train_rmse | val_rmse | test_rmse | test_mae | test_dir_acc | test_vs_naive |
|---|---|---|---|---|---|---|
| Ridge | 0.7794 | 0.8341 | 0.8189 | 0.6506 | 0.8455 | 0.8732 |
| RandomForest | 0.7649 | 0.8211 | 0.7934 | 0.6421 | 0.8618 | 0.8459 |
| HistGB | 0.7578 | 0.8293 | 0.7979 | 0.6390 | 0.8618 | 0.8507 |
| ANN | 0.7729 | 0.8287 | 0.8034 | 0.6427 | 0.8455 | 0.8566 |
| naive | 0.8395 | 0.9078 | 0.9379 | 0.6667 | nan | 1.0000 |
| drift | 0.8395 | 0.9080 | 0.9384 | 0.6690 | 0.4715 | 1.0006 |

Picked on val: **RandomForest**. Checks: L1 pass, L2 pass, L3 pass, L4 pass, L5 pass, N1 pass, O1 pass

### 1m vs 5m on the same timestamps (every 5 minutes)

| interval | model | test_rmse | val_rmse | test_naive_rmse | val_naive_rmse | test_vs_naive | val_vs_naive | main |
|---|---|---|---|---|---|---|---|---|
| 1m | HistGB | 0.7954 | 0.8351 | 0.9379 | 0.9078 | 0.8481 | 0.9199 | False |
| 5m | RandomForest | 0.7934 | 0.8211 | 0.9379 | 0.9078 | 0.8459 | 0.9045 | True |

Main interval (lower val RMSE): **5m**

### 5m with features from the other interval

| model | setting | n_features | cross_added | params | val_rmse | test_rmse |
|---|---|---|---|---|---|---|
| RandomForest | without cross | 8 | - | max_depth=3, min_samples_leaf=100, max_features=1.0 | 0.8306 | 0.7936 |
| RandomForest | with all cross | 14 | x1_ret_1bar, x1_rv_5m, x1_rv_15m, x1_zero_vol_frac_15m, x1_close_loc_5m, x1_signed_vol_5m | max_depth=3, min_samples_leaf=50, max_features=sqrt | 0.8273 | 0.8121 |
| RandomForest | with selected cross | 10 | x1_ret_1bar, x1_signed_vol_5m | max_depth=3, min_samples_leaf=50, max_features=sqrt | 0.8332 | 0.8186 |
| RandomForest | naive | 0 | - | - | 0.9078 | 0.9379 |

Split: train 2026-09-28 to 2026-10-09 (10 days) | val 2026-10-12 to 2026-10-19 (4 days) | test 2026-10-20 to 2026-10-26 (4 days)
<!-- AUTO:RESULTS:END -->

## อ่านผลยังไง

ตัวเลขในหัวข้อนี้มาจากการรันวันที่ 28 ต.ค. 2569 ถ้ารันใหม่แล้วตัวเลขในตารางข้างบนเปลี่ยน ให้เช็กข้อสรุปนี้อีกครั้ง

**1. ทุกโมเดลชนะ naive บน RMSE ทั้ง val และ test** โมเดลที่เลือกจาก val ได้ RMSE บน test ต่ำกว่าราคาไม่เปลี่ยนราว 13% (1m HistGB 0.767 เทียบ 0.882 บาท, 5m RandomForest 0.793 เทียบ 0.938 บาท) drift แทบเท่ากับ naive เพราะผลตอบแทนเฉลี่ย 15 นาทีใกล้ 0

**2. สิ่งที่โมเดลจับได้คือการเด้งของราคาซื้อขายล่าสุด ยังไม่ใช่แนวโน้ม** feature ที่สำคัญที่สุดตาม permutation importance คือ `rsi_14` (1m) และ `close_loc_15m` (5m) ซึ่งทั้งคู่บอกว่าราคาปิดอยู่ขอบบนหรือขอบล่างของช่วงล่าสุด ราคาปิดของแท่งคือราคาซื้อขายรายการสุดท้าย ซึ่งสลับระหว่างราคาเสนอซื้อกับเสนอขายที่ห่างกัน 1 ช่อง (1 บาท) ถ้าปิดที่ขอบบน 15 นาทีต่อมามักลงมา 1 ช่อง ถ้าปิดที่ขอบล่างมักขึ้น 1 ช่อง (Roll 1984) direction accuracy ที่ดูสูง (85-87% ของแถวที่ราคาขยับจริง) ก็มาจากเรื่องนี้ ช่องราคา 1 บาทเท่ากับ 0.3% และต้นทุนไป-กลับราว 0.64-0.75% จึงยังเอาไปเทรดทำกำไรไม่ได้ (ดูแผน 1m หัวข้อ 3)

**3. MAE ของโมเดลไม่ดีกว่า naive** (1m: 0.63 เทียบ 0.61, 5m: 0.64 เทียบ 0.67) เพราะ 45-47% ของแถวราคาอีก 15 นาทีเท่าเดิม naive ถูกเป๊ะในแถวเหล่านั้น ส่วนโมเดลทายเป็นทศนิยมระหว่างช่องราคา RMSE ลงโทษความผิดพลาดใหญ่หนักกว่า โมเดลจึงชนะบน RMSE จากแถวที่ราคาขยับ แต่เสียบน MAE จากแถวที่ไม่ขยับ ถ้าวัดด้วย MAE ข้อสรุปข้อ 1 จะไม่เป็นจริง

**4. 1m กับ 5m แทบเท่ากัน** บน timestamp เดียวกัน (ทุก 5 นาที) val ต่างกันแค่ 0.014 บาท (0.835 เทียบ 0.821) และ test ต่างกัน 0.002 บาท เลือก **5m เป็นตัวหลัก** ตามกติกา (val ต่ำกว่า) และเพราะมีข้อมูล 79 วัน learning curve ของ 5m บอกว่าเทรนแค่ 5-10 วันได้ผลเท่า naive ต้องใช้ 20 วันขึ้นไปถึงเริ่มชนะ ส่วน 1m เทรน 7 วันดีที่สุด แต่มีให้แค่ 9 วัน

**5. เอา 1m มาเป็น feature ของ 5m ไม่ช่วย** การทดลองนี้ต้องใช้แค่ 18 วันที่ 1m มีข้อมูล (train 10 วัน) ใส่ feature 1m ทั้งหมด val ดีขึ้นเล็กน้อย (0.831 → 0.827) แต่ test แย่ลง (0.794 → 0.812) และชุดที่ forward selection เลือก (`x1_ret_1bar`, `x1_signed_vol_5m`) แย่ลงทั้งสองชุด จึงใช้ 5m แบบไม่มี feature ข้ามความถี่

**6. Overfitting ที่เจอและแก้แล้ว** รอบแรกเลือกค่าที่ CV ต่ำสุดเป๊ะๆ 1m overfit ชัด (RandomForest train 0.630 / val 0.844, ANN val 1.06 แย่กว่า naive) เปลี่ยนเป็นกฎ one-standard-error (รายละเอียดใน `tuning/README.md`) แล้วการเช็ก O1 ผ่านทุกโมเดล และ test ของ RandomForest 1m ดีขึ้นจาก 0.770 เป็น 0.765

**7. Leakage และ normalization** ผ่านทุกข้อ (L1-L5, N1) ดู `results/1m/checks.md` และ `results/5m/checks.md`

**ข้อจำกัด:** val และ test มีแค่ 4 วัน (1m: 1,080 แถว, 5m: 216 แถว) ผลต่างระดับ 0.01 บาทอาจเป็นแค่ความบังเอิญของวัน และข้อมูล 1m มีแค่ 18 วันเพราะ TradingView เก็บย้อนหลังได้ราว 1 เดือน (ดู `data/README.md`)

## วิธีรัน

```bash
cd "Stock trading"
~/.venvs/cn340-cnn/bin/pip install -r requirements.txt
~/.venvs/cn340-cnn/bin/python advanc/ml/task1_price/run.py                 # ทุกอย่าง
~/.venvs/cn340-cnn/bin/python advanc/ml/task1_price/run.py --interval 5m   # ความถี่เดียว
~/.venvs/cn340-cnn/bin/python advanc/ml/task1_price/run.py --fast          # grid เล็ก เช็กว่ารันได้
```

## ไฟล์

```
advanc/ml/task1_price/
├── run.py                  สั่งรันทุกขั้น + เขียนผลลง README
├── pipeline.py             ขั้นตอนทั้งหมดของแต่ละความถี่ + เทียบ 1m/5m + ทดลอง feature ข้ามความถี่
├── config.py               ค่าคงที่ (horizon 15 นาที, ช่วงเวลา, จำนวนวัน val/test)
├── data/                   loader.py, targets.py, splits.py, dataset.py
├── features/               build.py, cross.py, README.md (อธิบาย feature + อ้างอิง)
├── selection/              sfs.py (forward + backward)
├── models/                 factory.py (4 โมเดล + grid)
├── tuning/                 search.py, README.md (ปรับอะไร เพราะอะไร)
├── evaluation/             metrics.py, baselines.py, checks.py, report.py
├── visualization/          plots.py
└── results/
    ├── SUMMARY.md, run_info.json
    ├── 1m/ และ 5m/          scores.csv, checks.md, selected_features.json, best_params.json,
    │                        selection_*.csv, tuning_*.csv, predictions_*.csv, learning_curve.csv,
    │                        permutation_importance.csv, figures/*.png
    └── compare/             interval_comparison.*, cross_features.*, cross_forward.csv
```
