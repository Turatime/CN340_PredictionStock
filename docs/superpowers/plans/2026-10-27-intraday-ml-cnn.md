# Intraday ML + CNN (Task 1-4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** สร้าง pipeline ใหม่บน branch `final` ที่ใช้ข้อมูล 1 นาทีของ ADVANC/KBANK ทำ Task 1-4 ทั้งสาย ML และ CNN โดยเทรนจาก "ข้อมูลไม่กี่วันล่าสุด" แทนข้อมูลย้อนหลังหลายปีแบบเดิม · แล้ว **เทียบกับแท่ง 5 นาที** (Task 14) และเพิ่ม **ชั้นฐานระยะยาว** ตามที่อาจารย์แนะนำ ทั้งแบบ feature (Task 15) และแบบเอาโมเดลระยะยาวมาเป็น feature ของโมเดลระยะสั้น (stacking, Task 16)

**Architecture:** แพ็กเกจกลาง `intraday/` (โหลดข้อมูล, target, feature, การแบ่ง fold, metric, ต้นทุน) ใช้ร่วมกันทุก task · แต่ละ task มี `tasks/taskN_*/run.py` ของตัวเอง เรียก walk-forward runner ตัวเดียว (`intraday/wfv.py`) ที่สลับได้ระหว่าง family `ml` (scikit-learn) กับ `cnn` (PyTorch) · Task 4 อ่านผลทำนายนอกชุดเทรนของ Task 1/2 มาจำลองเทรด

**Tech Stack:** Python 3.9.6 (venv `~/.venvs/cn340-cnn`), pandas 2.3.3, numpy 1.26.4, scikit-learn 1.6.1, scipy 1.13.1, matplotlib 3.9.4, torch 2.2.2 (CPU), pytest, websockets 13.1 + certifi (ดึงข้อมูล)

**Spec:** ส่วน "Design" ในไฟล์นี้ (ไม่มี spec แยก) · ที่มา: คำขอของผู้ใช้ 27 ต.ค. 2026 + ผลเดิมใน `origin/main` (README, `TASK4_PLAN.md`, `cnn/README.md`, `cnn/PROGRESS.md`) + `origin/feat/spectrogram-cnn` (`ploy-v2/spectro_cnn/README.md`)

---

## Design

### 1. ปัญหาของรอบที่แล้ว (สิ่งที่แผนนี้แก้)

| # | ปัญหาเดิม | หลักฐานใน repo | แผนนี้แก้ยังไง |
|---|---|---|---|
| 1 | **เทรนจากข้อมูลไกลเกินไป** ใช้ daily 2021-2026, train window 2-3 ปีต่อ fold ตลาดเปลี่ยนสภาพ (non-stationary) ระหว่างนั้น | README main ส่วน WFV: Fold 3 train 2023-2025 → test 2026 | เทรนด้วย **1, 3, 5 หรือ 8 วันล่าสุด** (1m; 5m ใช้ 5, 20, 40 วัน · เลือกบน val) และมีตัวเลือก "ใช้ทุกวันที่มี" ไว้เทียบ เพื่อตอบตรง ๆ ว่าข้อมูลใกล้ดีกว่าจริงไหม |
| 2 | ข้อมูลน้อย: daily ~1,300 แถว, ภาพ CNN ซ้อนกัน 63/64 วัน ข้อมูลอิสระจริงน้อยมาก | `spectro_cnn/README.md` ข้อสรุปข้อ 3 | ใช้ 1 นาที: ~280 จุดตัดสินใจต่อวันต่อหุ้น |
| 3 | Same-Day เดิมใช้ `Close.shift(1)`+`Open` แทนราคา 16:00 (ไม่ใช่ราคา intraday จริง) | README main หมายเหตุ Data Hygiene | ใช้ราคาจริงทุกนาที ไม่มีตัวแทน |
| 4 | Task 3 เดิมคิดจากราคาปรับปันผล ไม่มีความหมายจริง | README main Task 3 | ข้อมูล TradingView เป็นราคากระดานจริง ช่องราคา 1 บาท (ราคาอยู่ 200-400) คู่/คี่ = ช่องราคาจริง |
| 5 | Task 4 เลือกกลยุทธ์บน val แล้วรายงานบน val เดิม / ไม่หักค่าธรรมเนียม | `TASK4_PLAN.md` ข้อ 2.1, 2.3 | เลือกบนวัน val ของแต่ละ fold → ใช้กับวัน test ครั้งเดียว · หักค่าคอม+VAT+ครึ่งช่องราคาทุกขา · long-only |
| 6 | ผลรันซ้ำไม่คงที่เพราะเวอร์ชันไลบรารี (xgboost 3.2 vs 3.4) | `TASK4_PLAN.md` ข้อ 2.6 | ใช้ venv เดียว pin เวอร์ชัน, ไม่ใช้ xgboost/catboost (ใช้ `HistGradientBoosting` ของ sklearn), ตั้ง seed |

### 2. งานวิจัย/Kaggle ที่ยืมวิธีมา

| แหล่ง | เขาทำอะไร | ยืมอะไรมาใช้ |
|---|---|---|
| Kaggle **Optiver – Trading at the Close** (ทำนายราคาช่วงประมูลปิดของ Nasdaq, target = การเปลี่ยนแปลงราคาเป็น basis point ใน 60 วินาที, วัดด้วย MAE) — https://www.kaggle.com/competitions/optiver-trading-at-the-close · https://optiver.com/kaggle-and-optiver-predicting-nasdaqs-closing-cross-auction-movements/ | feature แบบ rolling (ค่าเฉลี่ย/ส่วนเบี่ยงเบนในหน้าต่าง), feature เวลา (วินาทีในช่วง), GBDT (LightGBM) เป็นตัวหลัก | Task 1 ทำนาย **ผลตอบแทน (bps) แล้วแปลงเป็นราคา** + วัด MAE เทียบ "ราคาไม่เปลี่ยน" · feature rolling + เวลาในวัน · GBDT ใช้ `HistGradientBoosting` (แนวคิดเดียวกับ LightGBM, อยู่ใน sklearn) · เราไม่มีข้อมูล order book/imbalance จึงใช้ได้แค่ OHLCV |
| **Jiang, Kelly, Xiu (2023) "(Re-)Imag(in)ing Price Trends"**, Journal of Finance 78(6) — https://economics.yale.edu/research/re-imagining-price-trends | แปลงกราฟราคาเป็นรูปภาพแล้วให้ CNN หา pattern ที่ทำนายผลตอบแทน | CNN representation แบบ **`candle`** (แท่งเทียน+volume ขาวดำ) |
| ตัวอย่าง spectrogram ในห้อง (`Sheet Final/lecture_5.pdf`, `CNN-Image.pdf`) + `cnn/common/imaging.py` เดิม | CWT/STFT แปลงสัญญาณเป็นภาพ เวลา × ความถี่ | CNN representation แบบ **`cwt`** (Ricker wavelet) และสถาปัตยกรรม Conv3x3→ReLU→MaxPool ×3 ตามชีท |
| arXiv 2605.17724 (LSTM vs GBDT บน 5-min futures) — https://arxiv.org/pdf/2605.17724 | walk-forward แบบเคร่ง พบว่าไม่มี config ไหนชนะ base rate อย่างมีนัย | ตั้งความคาดหวังตามจริง: **ต้องเทียบ baseline ทุกตัว + p-value** และนับตัวอย่างแบบไม่ซ้อนกันตอนทดสอบนัยสำคัญ |
| Ghosh, Neufeld, Sahoo (2022) intraday LSTM/RF — https://arxiv.org/pdf/2004.10178 | ผลตอบแทนเทียบราคาเปิดวัน + intraday return ช่วยให้ทำนายดีขึ้น | feature `day_ret` (เทียบราคาเปิดวันนี้) และ `gap` (เปิดวันนี้เทียบปิดเมื่อวาน) |
| López de Prado — purging/embargo (ใช้ในโปรเจกต์เดิมแล้ว) | กันข้อมูลรั่วเมื่อ label ซ้อนเวลา | แบ่ง fold **เป็นวันทั้งวัน** label ไม่ข้ามวัน จึงไม่มีการซ้อนระหว่าง train/val/test โดยอัตโนมัติ |

### 3. นิยาม Task (ทุก task ตัดสินใจ "ทุกนาที t" ในช่วงซื้อขายปกติ, มองไปข้างหน้า H = 15 นาที)

ช่วงเวลาจากข้อมูลจริง (เช็กแล้ว 27 ต.ค.): ประมูลเปิดเช้า 09:55-09:59 · **เช้า 10:00-12:29** · ประมูลเปิดบ่าย 13:55-13:59 · **บ่าย 14:00-16:29** · ATC 16:30-16:39

| Task | คำถาม ณ นาที t | Label | ตัวเทียบ (baseline) | Metric หลัก |
|---|---|---|---|---|
| 1 ราคา | ราคาอีก 15 นาทีเป็นเท่าไร | `y_price` = close ที่ t+15 (`y_ret` = ผลตอบแทน, ใช้เทรน) | ราคาไม่เปลี่ยน (`naive`) | MAE/RMSE (บาท) เทียบ naive, Dir Acc |
| 2 ทิศทาง | อีก 15 นาทีราคา **ขึ้นจริง** ไหม | `y_up` = 1 ถ้า close(t+15) > close(t), เท่าเดิมหรือลง = 0 | ทายคลาสส่วนใหญ่ (`majority`) | Acc, Balanced Acc, AUC, p-value |
| 3 คู่/คี่ | อีก 15 นาที ราคา (ปัดลง) เป็นเลขคู่ไหม | `y_even` = 1 ถ้า floor(close(t+15)) % 2 == 0 | `majority` และ **`persist_parity`** (ทายคู่/คี่เท่าตอนนี้) | Acc, Balanced Acc, p-value เทียบ baseline ที่ดีกว่า |
| 4 เทรด | ควรซื้อตอนนี้แล้วขายอีก 15 นาทีไหม | จาก OOS prediction ของ Task 1+2 | ไม่เทรด / ซื้อเปิดขายปิดทุกวัน | กำไรสุทธิหลังค่าธรรมเนียม, จำนวนเทรด, win rate, MDD |

กติกา label: t+15 ต้องอยู่ **ช่วงเดียวกันของวันเดียวกัน** (เช้าหรือบ่าย) ไม่งั้นทิ้งแถวนั้น (ไม่ถือข้ามพักเที่ยง/ข้ามคืน)

ข้อที่ต้องรู้ก่อน: ช่องราคา 1 บาทที่ราคา ~244-338 = 0.30-0.41% ของราคา ต้นทุนไป-กลับ ≈ 0.336% + 1 ช่อง ≈ **0.64-0.75%** ซึ่งใหญ่กว่าการขยับปกติใน 15 นาที → Task 4 มีโอกาสสูงที่ "ไม่เทรด" จะชนะ ต้องรายงานตามจริง

### 4. การแบ่งข้อมูล (แก้ปัญหา "ข้อมูลไกลเกิน")

```
วันทำการ:  d0 d1 d2 d3 d4 d5 d6 d7 d8 | d9 d10 ... d17   (18 วันตอนนี้; เพิ่มเองทุกวันจาก GitHub Action)
                                     ^ test_start = max(window)+1 = 9

Fold ของวัน test d:  val = d-1,  train = W วันก่อน val   (1m: W ∈ {1, 3, 5, 8, all} · 5m: W ∈ {5, 20, 40, all})
  ขั้น 1 (เลือก): fit บน train(W) → ทาย val → เลือก (model, W) ที่ loss บน val ต่ำสุด
  ขั้น 2 (ทดสอบ): fit ใหม่บน W วันล่าสุด "จบที่ val" (เลื่อนหน้าต่าง 1 วันให้สดที่สุด) → ทาย test วันเดียว ครั้งเดียว
```
- แบ่งเป็นวันทั้งวัน + label ไม่ข้ามวัน → ไม่มี label ซ้อนข้าม train/val/test (embargo เกิดเองตามธรรมชาติ)
- `all` = ใช้ทุกวันก่อน val (expanding) ใส่ไว้เทียบ ถ้า W สั้นชนะบ่อย = หลักฐานว่าข้อมูลไกลทำให้แย่จริง
- ทุก W ใช้วัน test ชุดเดียวกัน (d9 เป็นต้นไป) จึงเทียบกันได้ตรง ๆ

### 5. Flow ทั้งระบบ

```mermaid
flowchart TD
    A[GitHub Action 17:30 น. จ-ศ<br/>scripts/fetch_intraday.py] -->|merge ต่อท้าย| B[(data/ADVANC_1m.csv<br/>data/KBANK_1m.csv)]
    B --> C[intraday/data.py<br/>load_bars → to_minute_grid<br/>เติมนาทีที่ไม่มีเทรด, ติดป้ายช่วงเช้า/บ่าย]
    C --> D[intraday/targets.py<br/>y_price y_ret y_up y_even ที่ t+15]
    C --> E[intraday/features.py<br/>17 feature แบบ causal]
    C --> F[intraday/cnn/imaging.py<br/>ภาพ candle 64x64 / cwt 32x64]
    D & E & F --> G[intraday/dataset.py<br/>build_dataset]
    G --> H[intraday/splits.py<br/>fold รายวัน 1m: W ∈ 1,3,5,8,all · 5m: 5,20,40,all]
    H --> I{intraday/wfv.py<br/>run_wfv}
    I -->|family=ml| J[ridge / logreg / hgb + baselines]
    I -->|family=cnn| K[SmallCNN 3 seed]
    J & K --> L[(results/taskN/&lt;family&gt;_predictions.csv<br/>แถว val + test)]
    L --> M[Task 1-3 run.py<br/>metric + p-value + กราฟ + summary.md]
    L --> N[Task 4 run.py<br/>เลือกกลยุทธ์บน val → เทรดบน test<br/>หักค่าธรรมเนียม]
    M & N --> O[results/REPORT.md<br/>ตารางเทียบ ML vs CNN vs baseline<br/>+ ตาราง W สั้น vs ยาว]
```

### 6. นอกขอบเขต (ตั้งใจไม่ทำ)
- "16:00 → ราคาปิด ATC" แบบเดิม: ได้ 1 ตัวอย่างต่อวัน × 18 วัน เทรนไม่ได้
- order book / imbalance แบบ Optiver: ไม่มีข้อมูล
- หน้าเว็บ `web/`: ไม่แตะในแผนนี้
- LSTM/Transformer: ข้อมูลน้อย และชีทวิชาเน้น CNN

### 7. ความถี่ข้อมูล + ชั้นเวลา (เพิ่ม 27 ต.ค. ตามคำแนะนำอาจารย์)

คำแนะนำ: "เทรน 1 เดือน เห็นแพทเทิร์นระยะยาว/รายสัปดาห์ (ศุกร์เทขาย) · เทรน 1 อาทิตย์ เห็นแพทเทิร์นรายวัน · เทรน 1 วัน เห็นแพทเทิร์นรายชั่วโมง · เอาพฤติกรรมระยะยาวมาเป็นฐาน"

ความลึกข้อมูล TradingView ที่วัดจริง (27 ต.ค. 2026, KBANK/ADVANC): **1m ถึง 2026-09-28 (~1 เดือน)** · 5m ถึง 2026-06-29 (~4 เดือน) · 15m ถึง 2025-11-03 · 30m ถึง 2025-01-02 · **1h ถึง 2024-01-02** · 1D ถึงวันเข้าตลาด (ทุกความถี่ย่อยได้ ~5,000 แท่ง)

| ชั้น | แพทเทิร์นที่อยากเห็น | ต้องมีอะไร | ข้อมูลที่ใช้ | ทำใน |
|---|---|---|---|---|
| ระยะยาว / รายสัปดาห์ | ศุกร์เทขาย (ผลของวันในสัปดาห์) | **จำนวนสัปดาห์เยอะ** (1 เดือน = 4 ศุกร์ ช่วงนี้มีจริงแค่ 2 เพราะ 16, 23 ต.ค. ตลาดปิด · ความถี่แท่งเล็กลงไม่ได้เพิ่มจำนวนศุกร์) | 1h ตั้งแต่ 2024 (~130+ ศุกร์) | Task 15: feature + `friday_study` |
| 1 เดือน | รูปแบบในวันที่เกิดซ้ำ, แนวโน้มรายเดือน | ~20 วัน | 5m (1m มีไม่ถึง 1 เดือนที่ยังเหลือ val/test) | Task 14 (W=20), Task 16 (โมเดลระยะยาว) |
| 1 อาทิตย์ | รูปแบบรายวัน (เปิด/พักเที่ยง/ก่อนปิด) | 5 วันทำการ (ไม่ใช่ 7 วันปฏิทิน) | 1m และ 5m, W=5 | Task 8/11/14 |
| 1 วัน | โมเมนตัมรายชั่วโมงในวัน | วันล่าสุด | 1m, W=1 | Task 8/11 (เพิ่ม W=1) |

**"เอาระยะยาวมาเป็นฐาน" ทำได้ 2 แบบ เทียบกันทั้งคู่:**
1. **Feature (Task 15):** คำนวณสถิติระยะยาวจาก 1h ด้วยข้อมูล *ก่อนวันนั้น* เท่านั้น (เช่น ผลตอบแทนเฉลี่ยของวันศุกร์ช่วงบ่าย 52 สัปดาห์ที่ผ่านมา) แล้วใส่เป็นคอลัมน์ให้โมเดลระยะสั้น · ง่าย ไม่มีความเสี่ยงรั่ว
2. **Stacking (Task 16):** โมเดลระยะยาว L (5m, เทรน 20 วัน) รัน walk-forward ทุกวัน → ผลทาย *นอกชุดเทรน* ของ L ทุกวัน (รวมวันที่เป็น train ของโมเดลสั้น) กลายเป็น feature `p_long`/`ret_long` ของโมเดลสั้น S (1m) · ต้อง OOS ทุกแถว ไม่งั้น S จะเรียนจากผลทายที่ L เคยเห็นคำตอบแล้ว (รั่ว)

ข้อ 1 ของตารางปัญหา (ข้อมูลไกลทำให้แย่) ยังถือตามเดิม: ข้อมูลไกลใช้แค่เป็น **ฐาน/feature** ไม่ใช้เป็นชุดเทรนหลัก และต้องมีแถว "ไม่ใส่ฐาน" ไว้เทียบเสมอ

**กติกาเทียบ 1m vs 5m ให้ยุติธรรม (Task 14):**
- **วัน test ชุดเดียวกัน:** ตั้งแต่ `TEST_FROM = 2026-10-08` (= d9 ของข้อมูล 1m)
- **จุดตัดสินใจเดียวกัน:** แท่ง 5m ที่ป้ายเวลา 10:00 ปิดตอน 10:04:59 = ข้อมูลเท่ากับแท่ง 1m ป้าย 10:04 → เทียบเฉพาะแถวที่ `decision_minute` ตรงกัน (`decision_minute = minute + bar_minutes − 1`) · target เดียวกัน = close ที่ +15 นาที
- **แยกผลของ "ขนาดแท่ง" ออกจาก "ข้อมูลยาวขึ้น":** รัน 3 ชุด · A = 1m · B = 5m เฉพาะวันที่ 1m มี · C = 5m ทุกวัน (ย้อนถึง 29 มิ.ย.) · A vs B = ผลของขนาดแท่ง · B vs C = ผลของจำนวนวัน

---

## Global Constraints

- Python **3.9.6** ใน `~/.venvs/cn340-cnn` (เครื่องเป็น Mac Intel x86_64, torch ลงได้แค่ 2.2.2 บน 3.9) ทุกคำสั่งใช้ `PY=~/.venvs/cn340-cnn/bin/python`
- ทุกไฟล์ `.py` ขึ้นต้นด้วย `from __future__ import annotations` (Python 3.9 ไม่รองรับ `X | Y` ตอนรัน)
- เวอร์ชัน: pandas 2.3.3, numpy 1.26.4, scikit-learn 1.6.1, scipy 1.13.1, matplotlib 3.9.4, torch 2.2.2, pytest 8.3.3, websockets 13.1, certifi 2024.8.30 · ห้ามเพิ่ม xgboost/catboost/lightgbm/pywt
- เวลาทั้งหมดเป็น `Asia/Bangkok` (tz-aware)
- Horizon `H = 15` นาที, ช่วงซื้อขาย `morning = [10:00, 12:30)`, `afternoon = [14:00, 16:30)`
- ค่าคอม+VAT `0.00168` ต่อขา · slippage = ครึ่งช่องราคา SET ต่อขา · long-only · ไม่ถือข้ามช่วง
- ตารางช่องราคา SET: <2: 0.01 · <5: 0.02 · <10: 0.05 · <25: 0.10 · <100: 0.25 · <200: 0.50 · <400: 1.00 · ≥400: 2.00
- `WINDOW_GRID = {"1m": (1, 3, 5, 8, None), "5m": (5, 20, 40, None)}` (None = ทุกวันก่อน val · 1 = เทรน 1 วัน, 5 = 1 อาทิตย์, 20 = 1 เดือน), `TEST_START = 9`, `TEST_FROM = date(2026, 10, 8)`, `SEEDS = (0, 1, 2)`, `random_state=0` ทุกโมเดล sklearn
- `INTERVALS = ("1m", "5m")`, `BAR_MINUTES = {"1m": 1, "5m": 5, "1h": 60}` · ไฟล์ข้อมูล `data/<T>_<interval>.csv` · ทุก lookback และ horizon นิยามเป็น **นาที** แล้วแปลงเป็นจำนวนแท่งด้วย `max(1, k // bar_minutes)`
- matplotlib ใช้ backend `Agg`
- โฟลเดอร์ผลลัพธ์ `results/` commit เข้า git ได้ (csv/md/png) แต่ไม่ commit ไฟล์โมเดล (`*.pt`, `*.pkl`) และภาพ `*.npz`

## Review Focus

1. **นาทีที่ไม่มีการซื้อขาย** (ไม่มีแท่ง): ต้องเติมเป็นราคาเดิม volume 0 ไม่ใช่ข้ามไป ไม่งั้น "15 แถวข้างหน้า" ≠ 15 นาที → ทดสอบใน Task 1 (`test_minute_grid_fills_missing_minutes`)
2. **วันที่ข้อมูลไม่ครบ** (ดึงตอนตลาดยังเปิด, ครึ่งวัน): ห้ามสร้าง label จากแท่งที่ยังไม่มี → ทดสอบใน Task 3 (`test_targets_drop_when_future_missing`)
3. **ราคาเท่าเดิม (เสมอ) ใน Task 2**: เกิดบ่อยมากเพราะช่องราคา 1 บาท ต้องเป็น 0 และรายงานสัดส่วนเสมอ → ทดสอบใน Task 3 (`test_up_label_tie_is_zero`) และ Task 8 (คอลัมน์ `tie_rate` ใน summary)
4. **ราคาข้ามขอบช่องราคา** (200/400 บาท): ต้นทุนต้องเปลี่ยนตาม → ทดสอบใน Task 6 (`test_set_tick_boundaries`)
5. **วันเงียบจน label มีคลาสเดียวใน train** (เช่น y_up = 0 ทั้งหมด): LogisticRegression จะ error → ต้องถอยไปใช้ majority → ทดสอบใน Task 7 (`test_single_class_train_falls_back_to_majority`)

---

## File Structure

```
Stock trading/   (branch final)
├── requirements.txt              # ML + fetch (ไม่มี torch) — ใช้ใน GitHub Action
├── requirements-cnn.txt          # torch==2.2.2
├── pytest.ini                    # testpaths = tests
├── .gitignore                    # *.pt *.pkl *.npz __pycache__ .DS_Store .vercel
├── scripts/fetch_intraday.py     # ดึง 1m จาก TradingView แล้ว merge เข้า data/
├── .github/workflows/collect_intraday.yml   # แทน daily_trading.yml (ไฟล์เดิมเรียกสคริปต์ที่ไม่มีแล้ว)
├── intraday/
│   ├── __init__.py
│   ├── config.py                 # ค่าคงที่ทั้งหมดใน Global Constraints
│   ├── data.py                   # load_bars, to_minute_grid
│   ├── targets.py                # make_targets
│   ├── features.py               # build_features, FEATURE_NAMES
│   ├── splits.py                 # Fold, make_folds
│   ├── metrics.py                # regression/classification metrics, binomial p, non_overlapping
│   ├── costs.py                  # set_tick, round_trip_cost
│   ├── dataset.py                # build_dataset → Dataset
│   ├── wfv.py                    # run_wfv (ทั้ง ml และ cnn)
│   ├── report.py                 # summary markdown + กราฟ
│   ├── ml/models.py              # make_learner (sklearn + baselines)
│   └── cnn/
│       ├── imaging.py            # candle_image, cwt_image, build_images
│       ├── model.py              # SmallCNN
│       └── learner.py            # CNNLearner (fit/predict, seeds, early stop)
├── tasks/
│   ├── task1_price/run.py
│   ├── task2_direction/run.py
│   ├── task3_evenodd/run.py
│   ├── task4_trading/run.py
│   └── run_all.py
├── tests/  test_data.py test_targets.py test_features.py test_splits.py test_metrics_costs.py
│           test_wfv_ml.py test_imaging.py test_cnn.py test_trading.py test_fetch.py
└── results/ task1/ task2/ task3/ task4/ REPORT.md
```

---

### Task 1: โครงโปรเจกต์ + โหลดข้อมูล + ตารางรายนาที

**ทำอะไร/ทำไม:** ตั้ง config กลางและฟังก์ชันอ่าน CSV · แปลงเป็น "ตารางครบทุกนาที" ในช่วงซื้อขาย เพราะนาทีที่ไม่มีคนซื้อขายจะไม่มีแท่ง ถ้าไม่เติม การเลื่อน 15 แถวจะไม่เท่ากับ 15 นาที

**Files:**
- Create: `requirements.txt`, `requirements-cnn.txt`, `pytest.ini`, `.gitignore`, `intraday/__init__.py`, `intraday/config.py`, `intraday/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces:
  - `config`: `TICKERS=("ADVANC","KBANK")`, `DATA_DIR: Path` (= `<repo>/data`), `RESULTS_DIR: Path`, `TZ="Asia/Bangkok"`, `HORIZON=15`, `SEGMENTS={"morning":("10:00","12:30"),"afternoon":("14:00","16:30")}`, `COMMISSION_PER_SIDE=0.00168`, `WINDOW_GRID`, `TEST_START=9`, `TEST_FROM`, `INTERVALS`, `BAR_MINUTES` (ตาม Global Constraints), `SEEDS=(0,1,2)`, `CNN_LOOKBACK=64`
  - `load_bars(ticker: str, data_dir: Path = DATA_DIR, interval: str = "1m") -> pd.DataFrame` — อ่าน `<ticker>_<interval>.csv` · index tz-aware `DatetimeIndex` ชื่อ `datetime`, คอลัมน์ `open high low close volume` (float), เรียงเวลา, ไม่ซ้ำ
  - `to_minute_grid(bars: pd.DataFrame, bar_minutes: int = 1) -> pd.DataFrame` — เฉพาะแท่งในช่วง morning/afternoon ของทุกวันที่มีข้อมูล ครบทุกช่อง `bar_minutes` นาที · ช่องที่ไม่มีแท่ง: `close` = close ล่าสุดก่อนหน้า (รวมแท่งประมูล), `open=high=low=close`, `volume=0` · เพิ่มคอลัมน์ `date` (`datetime.date`), `segment` (`"morning"|"afternoon"`), `minute` (นาทีเริ่มแท่งนับจาก 10:00 ของช่วงซื้อขาย: เช้า 0-149, บ่าย 150-299), `decision_minute` (= `minute + bar_minutes − 1` = นาทีที่แท่งปิด ใช้จับคู่ 1m กับ 5m), `day_open` (open แท่งแรกของวันรวมประมูล), `prev_close` (close แท่งสุดท้ายของวันก่อน, NaN วันแรก), `after_last_bar` (bool: แท่งนี้อยู่หลังแท่งจริงแท่งสุดท้ายของไฟล์ ใช้กันวันที่ดึงตอนตลาดยังเปิด) · grid ครอบคลุมช่วงเช้า+บ่ายเต็มทุกวันเสมอ (วันละ 300 / `bar_minutes` แท่ง)
  - `trading_days(grid: pd.DataFrame) -> list[datetime.date]`

- [ ] **Step 1: ติดตั้งแพ็กเกจที่ขาดใน venv**

Run: `~/.venvs/cn340-cnn/bin/pip install pytest==8.3.3 websockets==13.1 certifi==2024.8.30`
Expected: `Successfully installed ...` และ `~/.venvs/cn340-cnn/bin/python -c "import pytest, websockets, certifi"` ไม่มี error

- [ ] **Step 2: เขียน test ที่ fail**

```python
# tests/test_data.py
def _bars(rows):  # rows: list of (iso, o, h, l, c, v)
    df = pd.DataFrame(rows, columns=["datetime","open","high","low","close","volume"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.set_index("datetime")

def test_load_bars_parses_and_sorts(tmp_path):
    (tmp_path / "X_1m.csv").write_text("datetime,open,high,low,close,volume\n"
        "2026-10-01T10:01:00+07:00,2,2,2,2,5\n2026-10-01T10:00:00+07:00,1,1,1,1,5\n")
    df = load_bars("X", tmp_path)
    assert str(df.index.tz) == "Asia/Bangkok"
    assert list(df["close"]) == [1.0, 2.0]

def test_minute_grid_fills_missing_minutes():
    bars = _bars([("2026-10-01T09:58:00+07:00",9,9,9,9,1), ("2026-10-01T10:00:00+07:00",10,10,10,10,1),
                  ("2026-10-01T10:03:00+07:00",11,11,11,11,1)])
    g = to_minute_grid(bars)
    first = g.loc["2026-10-01 10:00":"2026-10-01 10:03"]
    assert list(first["close"]) == [10, 10, 10, 11]
    assert list(first["volume"]) == [1, 0, 0, 1]
    assert g["day_open"].iloc[0] == 9          # แท่งประมูล 09:58
    assert len(g[g["date"] == date(2026,10,1)]) == 300   # 150 เช้า + 150 บ่าย
    assert g.loc["2026-10-01 10:03", "after_last_bar"] == False and g.loc["2026-10-01 10:04", "after_last_bar"] == True

def test_minute_grid_excludes_auction_and_lunch():
    bars = _bars([("2026-10-01T10:00:00+07:00",1,1,1,1,1), ("2026-10-01T13:57:00+07:00",2,2,2,2,1),
                  ("2026-10-01T16:35:00+07:00",3,3,3,3,1)])
    g = to_minute_grid(bars)
    assert set(g["segment"]) == {"morning", "afternoon"}
    assert g.loc["2026-10-01 14:00", "close"] == 2   # ราคาจากประมูลบ่ายส่งต่อมา
    assert g.index.max().strftime("%H:%M") == "16:29"

def test_prev_close_comes_from_previous_day():
    bars = _bars([("2026-10-01T16:37:00+07:00",5,5,5,5,1), ("2026-10-02T10:00:00+07:00",6,6,6,6,1)])
    g = to_minute_grid(bars)
    assert g.loc["2026-10-02 10:00", "prev_close"] == 5

def test_5m_grid_has_60_bars_and_decision_minute():
    bars = _bars([("2026-10-01T09:55:00+07:00",9,9,9,9,1), ("2026-10-01T10:05:00+07:00",10,10,10,10,1)])
    g = to_minute_grid(bars, bar_minutes=5)
    assert len(g) == 60 and g.index[1].strftime("%H:%M") == "10:05"
    assert list(g["close"].iloc[:2]) == [9, 10]                     # 10:00 ไม่มีแท่ง → ราคาประมูล
    assert g.loc["2026-10-01 10:05", "decision_minute"] == 9 and g["minute"].max() == 295
```

- [ ] **Step 3: รันให้เห็นว่า fail**

Run: `~/.venvs/cn340-cnn/bin/python -m pytest tests/test_data.py -v`
Expected: FAIL `ModuleNotFoundError: No module named 'intraday'`

- [ ] **Step 4: เขียน `config.py`, `data.py`, ไฟล์ตั้งค่า**

`to_minute_grid`: สร้าง index นาทีของแต่ละวันที่มีแท่ง (`pd.date_range` ต่อช่วง, `inclusive="left"`), ใช้ `reindex` ของ close ทั้งหมด (รวมประมูล) แบบ `ffill` แล้วค่อยกรองเหลือนาทีใน grid · `requirements.txt` = pandas/numpy/scikit-learn/scipy/matplotlib/pytest/websockets/certifi ตามเวอร์ชันใน Global Constraints · `requirements-cnn.txt` = `-r requirements.txt` + `torch==2.2.2` · `.gitignore` ตาม Global Constraints

- [ ] **Step 5: รันให้ผ่าน**

Run: `~/.venvs/cn340-cnn/bin/python -m pytest tests/test_data.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add requirements.txt requirements-cnn.txt pytest.ini .gitignore intraday/ tests/test_data.py
git commit -m "feat(intraday): config and minute-grid data loader"
```

---

### Task 2: สคริปต์ดึงข้อมูล + GitHub Action สะสมข้อมูลทุกวัน

**ทำอะไร/ทำไม:** TradingView เก็บ 1 นาทีย้อนหลังได้แค่ ~1 เดือน ถ้าไม่ดึงเก็บทุกวัน ข้อมูลเก่าจะหายไปเรื่อย ๆ · ย้ายสคริปต์ `tvfetch.py` ที่ใช้ดึงชุดแรก (`/private/tmp/claude-501/-Users-timemy/0a524d67-12f9-4753-b36e-356c31f6cf5d/scratchpad/tools/tvfetch.py` — ถ้าหายไปแล้วให้เขียนใหม่ตาม Interfaces ข้างล่าง) เข้า repo และให้ merge ต่อท้ายไฟล์เดิมแทนเขียนทับ · ลบ workflow เดิมที่เรียกไฟล์ซึ่งไม่มีแล้ว

**Files:**
- Create: `scripts/fetch_intraday.py`, `.github/workflows/collect_intraday.yml`
- Delete: `.github/workflows/daily_trading.yml`
- Modify: `data/README.md` (เพิ่มย่อหน้า "อัปเดตอัตโนมัติ")
- Test: `tests/test_fetch.py`

**Interfaces:**
- Consumes: `config.TICKERS`, `config.DATA_DIR`
- Produces:
  - `fetch_bars(symbol: str, interval: str = "1") -> pd.DataFrame` (คอลัมน์และ index แบบเดียวกับ `load_bars`; ต่อ websocket `wss://data.tradingview.com/socket.io/websocket` แบบ `unauthorized_user_token`, `create_series` 5000 แล้ว `request_more_data` จนจำนวนแท่งไม่เพิ่ม, SSL ใช้ `certifi.where()`)
  - `merge_bars(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame` — รวม, timestamp ซ้ำให้ใช้ของ `new`, เรียงเวลา
  - CLI: `python scripts/fetch_intraday.py [--tickers ADVANC KBANK] [--intervals 1m 5m 1h] [--min-bars 100]` เขียน `data/<T>_<interval>.csv` (แปลง `1m→"1"`, `5m→"5"`, `1h→"60"` ตอนส่งให้ TradingView) · ถ้าดึงได้ < `--min-bars` ให้ exit code 1 และไม่เขียนไฟล์นั้น · 5m/1h ก็ต้อง merge ต่อท้ายทุกวันเหมือน 1m (5m จะหายเมื่อเก่ากว่า ~4 เดือน)

- [ ] **Step 1: เขียน test ที่ fail**

```python
# tests/test_fetch.py
def test_merge_bars_new_overrides_and_appends():
    old = _bars([("2026-10-01T16:29:00+07:00",1,1,1,1,1), ("2026-10-01T16:38:00+07:00",2,2,2,2,1)])
    new = _bars([("2026-10-01T16:38:00+07:00",3,3,3,3,9), ("2026-10-02T10:00:00+07:00",4,4,4,4,1)])
    m = merge_bars(old, new)
    assert list(m["close"]) == [1, 3, 4]
    assert m.index.is_monotonic_increasing

def test_cli_refuses_tiny_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_intraday, "fetch_bars", lambda s, interval="1": _bars([("2026-10-01T10:00:00+07:00",1,1,1,1,1)]))
    rc = fetch_intraday.main(["--tickers", "ADVANC", "--min-bars", "100", "--data-dir", str(tmp_path)])
    assert rc == 1 and not (tmp_path / "ADVANC_1m.csv").exists()
```
(`_bars` ย้ายไป `tests/conftest.py` ใช้ร่วมกับ `test_data.py`)

- [ ] **Step 2: รันให้เห็นว่า fail** — Run: `$PY -m pytest tests/test_fetch.py -v` · Expected: FAIL import error

- [ ] **Step 3: เขียน `scripts/fetch_intraday.py`** (มี `main(argv: list[str] | None = None) -> int` และ `--data-dir` default `config.DATA_DIR`) เขียน CSV รูปแบบเดิม `datetime,open,high,low,close,volume` เวลา ISO +07:00

- [ ] **Step 4: เขียน workflow** `collect_intraday.yml`: `on: schedule cron '30 10 * * 1-5'` (17:30 น. ไทย หลัง ATC) + `workflow_dispatch` · `permissions: contents: write` · setup-python `3.9` · `pip install -r requirements.txt` · รัน `python scripts/fetch_intraday.py` · ถ้า `data/` เปลี่ยน commit `data: append 1m bars $(date +%F)` แล้ว `git pull --rebase && git push` · ลบ `daily_trading.yml`

- [ ] **Step 5: รัน test ให้ผ่าน + ดึงจริง 1 ครั้ง**

Run: `$PY -m pytest tests/test_fetch.py -v && $PY scripts/fetch_intraday.py`
Expected: 2 passed · `<T>_1m.csv` มีจำนวนแท่ง ≥ เดิม (ADVANC ≥ 5,338) และแถวเดิมไม่หาย (`git diff --stat data/` มีแต่บรรทัดเพิ่ม/แก้แท่งท้ายวัน) · มี `<T>_5m.csv` เริ่ม ~2026-06-29 และ `<T>_1h.csv` เริ่ม ~2024-01-02 (ถ้า token แบบไม่ล็อกอินได้แท่งน้อยกว่านี้ ให้จดวันเริ่มจริงไว้ใน `data/README.md`)

- [ ] **Step 6: Commit**

```bash
git add scripts/ .github/workflows/ data/ tests/
git commit -m "feat(data): TradingView 1m fetcher and daily collection workflow"
```

> หมายเหตุ: endpoint นี้ไม่ใช่ API ทางการ และอาจถูกบล็อกจาก IP ของ GitHub Actions ได้ ถ้า workflow fail ให้รันเครื่องตัวเองทุกเย็นแทน

---

### Task 3: Target ของ Task 1-3

**ทำอะไร/ทำไม:** สร้างคำตอบที่ถูกของแต่ละนาที (ราคา/ทิศทาง/คู่คี่ อีก 15 นาที) · label ต้องไม่ข้ามพักเที่ยงหรือข้ามวัน และถ้านาทีข้างหน้ายังไม่มีข้อมูล (ดึงตอนตลาดเปิด) ต้องทิ้ง

**Files:** Create `intraday/targets.py` · Test `tests/test_targets.py`

**Interfaces:**
- Consumes: `to_minute_grid` (คอลัมน์ `date`, `segment`, `close`, `after_last_bar`)
- Produces: `make_targets(grid: pd.DataFrame, horizon: int = HORIZON, bar_minutes: int = 1) -> pd.DataFrame` (`horizon` เป็นนาที เลื่อน `horizon // bar_minutes` แถว · 5m: 3 แถว) index เดียวกับ grid, คอลัมน์ `y_price` (close ที่ t+h), `y_ret` (= y_price/close − 1), `y_up` (Int8: 1 ถ้า y_price > close), `y_even` (Int8: 1 ถ้า floor(y_price) % 2 == 0) · แถวที่ t+h ไม่อยู่ใน (date, segment) เดียวกันหรือเลยแท่งจริงล่าสุดของวัน = NaN ทุกคอลัมน์

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_targets_shift_within_segment(grid_one_day):        # fixture: 1 วันเต็ม close = 100 + นาที
    t = make_targets(grid_one_day, horizon=15)
    assert t.loc["2026-10-01 10:00", "y_price"] == grid_one_day.loc["2026-10-01 10:15", "close"]
    assert t.loc["2026-10-01 12:14", "y_price"] == grid_one_day.loc["2026-10-01 12:29", "close"]
    assert t.loc["2026-10-01 12:15":"2026-10-01 12:29", "y_price"].isna().all()   # ข้ามพักเที่ยง
    assert t.loc["2026-10-01 16:15":"2026-10-01 16:29", "y_price"].isna().all()   # ข้ามวัน

def test_up_label_tie_is_zero(flat_grid):                   # ราคาคงที่ทั้งวัน
    assert (make_targets(flat_grid, 15)["y_up"].dropna() == 0).all()

def test_even_label_uses_floor(grid_with_price_337_9):
    assert make_targets(grid_with_price_337_9, 15)["y_even"].dropna().iloc[0] == 0   # floor 337 = คี่

def test_targets_drop_when_future_missing(grid_partial_day): # แท่งจริงจบ 11:00 (ดึงกลางวัน)
    t = make_targets(grid_partial_day, 15)
    assert t.loc["2026-10-01 10:46":, "y_price"].isna().all()
```
(fixture อยู่ใน `tests/conftest.py`; `grid_partial_day` สร้างจาก bars ที่จบ 11:00)

- [ ] **Step 2: รันให้ fail** — `$PY -m pytest tests/test_targets.py -v` · Expected: FAIL import error
- [ ] **Step 3: เขียน `make_targets`** — `groupby(["date","segment"])` แล้ว `shift(-horizon)` ทั้ง `close` และ `after_last_bar` · แถวที่ t+h เป็น `after_last_bar` หรือไม่มี (ท้ายช่วง) = NaN
- [ ] **Step 4: รันให้ผ่าน** — Expected: 4 passed (และ `tests/test_data.py` ยังผ่าน)
- [ ] **Step 5: Commit** — `git commit -m "feat(intraday): task 1-3 targets at t+15"`

---

### Task 4: Feature แบบ causal (สาย ML)

**ทำอะไร/ทำไม:** แปลงราคา/volume เป็นตัวเลขที่โมเดลใช้ได้ โดยใช้ข้อมูลถึงนาที t เท่านั้น · ใช้ผลตอบแทน/อัตราส่วนแทนราคาดิบ (ราคาดิบไม่ stationary) · ได้แนวคิดจาก Optiver (rolling + เวลาในวัน) และ Ghosh et al. (เทียบราคาเปิดวัน)

**Files:** Create `intraday/features.py` · Test `tests/test_features.py`

**Interfaces:**
- Consumes: grid จาก Task 1
- Produces: `FEATURE_NAMES: tuple[str, ...]` (ตามลำดับนี้) และ `build_features(grid: pd.DataFrame, bar_minutes: int = 1) -> pd.DataFrame` (float64, index เดียวกับ grid)

ตัวเลขในชื่อ feature เป็น **นาที** · แท่ง 5m ใช้ `max(1, k // bar_minutes)` แท่ง (`ret_1` = 1 แท่งเสมอ, `rsi_14` = 14 แท่ง) · `minute_frac` ใช้ `decision_minute`

| ชื่อ | นิยาม (ทุกตัวใช้แค่ ≤ t) |
|---|---|
| `ret_1`,`ret_5`,`ret_15`,`ret_30`,`ret_60` | log(close_t / close_{t−k}) บน grid ทั้งเส้น (ข้ามวันได้ เพราะเป็นอดีต) |
| `vol_15`,`vol_60` | std ของ `ret_1` ใน k นาทีล่าสุด |
| `range_15` | (max high − min low) ใน 15 นาที / close |
| `volu_ratio_15` | sum volume 15 นาที ÷ (sum volume 240 นาที / 16) · ส่วนเป็น 0 → 1.0 |
| `vwap_dist` | close / VWAP สะสมตั้งแต่ต้นวัน − 1 (VWAP ยังไม่มี volume → 0.0) |
| `day_ret` | close / day_open − 1 |
| `gap` | day_open / prev_close − 1 (วันแรกไม่มีวันก่อน → 0.0 เพื่อไม่ให้ทั้งวันถูกตัดทิ้ง) |
| `rsi_14` | RSI 14 นาที แบบ Wilder (/100) |
| `minute_frac` | minute / 300 |
| `is_afternoon` | 1.0 ถ้า segment == afternoon |
| `parity_now` | floor(close) % 2 == 0 → 1.0 |
| `unchanged_frac_15` | สัดส่วนนาทีที่ `ret_1 == 0` ใน 15 นาทีล่าสุด |

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_feature_columns_in_order(grid_two_days):
    assert tuple(build_features(grid_two_days).columns) == FEATURE_NAMES and len(FEATURE_NAMES) == 17

def test_features_are_causal(grid_two_days):
    f0 = build_features(grid_two_days)
    t = grid_two_days.index[400]
    g = grid_two_days.copy(); g.loc[g.index > t, ["open","high","low","close"]] *= 1.5; g.loc[g.index > t, "volume"] += 999
    f1 = build_features(g)
    pd.testing.assert_frame_equal(f0.loc[:t], f1.loc[:t])

def test_ret_1_and_parity_values(grid_two_days):
    f = build_features(grid_two_days); i = grid_two_days.index[10]
    c = grid_two_days["close"]
    assert f.loc[i, "ret_1"] == pytest.approx(np.log(c.iloc[10] / c.iloc[9]))
    assert f.loc[i, "parity_now"] == float(np.floor(c.iloc[10]) % 2 == 0)

def test_5m_lookbacks_are_in_minutes(grid_two_days_5m):        # fixture: 2 วัน, bar_minutes=5
    f = build_features(grid_two_days_5m, bar_minutes=5); c = grid_two_days_5m["close"]; i = grid_two_days_5m.index[20]
    assert f.loc[i, "ret_15"] == pytest.approx(np.log(c.iloc[20] / c.iloc[17]))   # 15 นาที = 3 แท่ง
```
(ตารางข้างบนมี 17 ชื่อ)

- [ ] **Step 2: รันให้ fail** — Expected: FAIL import error
- [ ] **Step 3: เขียน `build_features`** ตามตาราง
- [ ] **Step 4: รันให้ผ่าน** — Expected: 4 passed
- [ ] **Step 5: Commit** — `git commit -m "feat(intraday): causal 1-minute features"`

---

### Task 5: แบ่ง fold รายวัน (หัวใจของการแก้ "ข้อมูลไกลเกิน")

**ทำอะไร/ทำไม:** สร้าง fold ตามหัวข้อ Design 4 · ทุก W ใช้วัน test ชุดเดียวกันเพื่อเทียบกันตรง ๆ

**Files:** Create `intraday/splits.py` · Test `tests/test_splits.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Fold: test_day: date; val_day: date; train_days: tuple[date, ...]; refit_days: tuple[date, ...]` (`refit_days` = W วันล่าสุดจบที่ val_day รวม val)
  - `make_folds(days: list[date], window: int | None, test_start: int = TEST_START, test_from: date | None = None) -> list[Fold]` (`window=None` → train = ทุกวันก่อน val, refit = ทุกวันถึง val) · ถ้า `len(days) <= test_start` คืน `[]` · ถ้าให้ `test_from` วัน test แรก = วันแรกที่ ≥ `test_from` และมีวันก่อนหน้าพอสำหรับ window + val (ใช้กับ 5m ให้ได้วัน test ชุดเดียวกับ 1m)

- [ ] **Step 1: เขียน test ที่ fail**

```python
DAYS = [date(2026,10,1) + timedelta(days=i) for i in range(18)]
def test_fold_layout_window_3():
    f = make_folds(DAYS, 3)
    assert len(f) == 9 and f[0].test_day == DAYS[9] and f[0].val_day == DAYS[8]
    assert f[0].train_days == tuple(DAYS[5:8]) and f[0].refit_days == tuple(DAYS[6:9])
def test_all_windows_share_test_days():
    assert {tuple(x.test_day for x in make_folds(DAYS, w)) for w in (1, 3, 5, 8, None)} == {tuple(DAYS[9:])}
def test_test_from_aligns_long_history():
    long_days = [date(2026,6,1) + timedelta(days=i) for i in range(60)]
    f = make_folds(long_days, 20, test_from=date(2026,7,15))
    assert f[0].test_day == date(2026,7,15) and len(f[0].train_days) == 20
def test_expanding_window_uses_all_prior_days():
    f = make_folds(DAYS, None)[-1]
    assert f.train_days == tuple(DAYS[:16]) and f.refit_days == tuple(DAYS[:17])
def test_no_overlap_between_train_val_test():
    for w in (1, 3, 5, 8, None):
        for x in make_folds(DAYS, w):
            assert x.val_day not in x.train_days and x.test_day not in x.refit_days
def test_too_few_days_returns_empty():
    assert make_folds(DAYS[:9], 3) == []
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน `splits.py`** · **Step 4: รันให้ผ่าน** (6 passed)
- [ ] **Step 5: Commit** — `git commit -m "feat(intraday): day-based walk-forward folds"`

---

### Task 6: Metric + ต้นทุนซื้อขาย

**ทำอะไร/ทำไม:** วัดผลแบบเดียวกันทุก task และทุก family · p-value นับเฉพาะตัวอย่างที่ไม่ซ้อนกัน (ทุก 15 นาที) เพราะ label ของนาทีติดกันซ้อนกัน 14/15 นาที ถ้านับทุกนาทีจะได้ p-value เล็กเกินจริง

**Files:** Create `intraday/metrics.py`, `intraday/costs.py` · Test `tests/test_metrics_costs.py`

**Interfaces:**
- Produces:
  - `set_tick(price: float) -> float` ตามตารางใน Global Constraints
  - `round_trip_cost(price: float) -> float` = `2 * (COMMISSION_PER_SIDE + set_tick(price) / 2 / price)` (สัดส่วน ไม่ใช่ %)
  - `non_overlapping(minute: pd.Series | np.ndarray, horizon: int) -> np.ndarray` (bool) — True เมื่อ `minute % horizon == 0`
  - `regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_naive: np.ndarray) -> dict` คีย์ `mae, rmse, mae_naive, rmse_naive, mae_gain` (= mae_naive − mae), `dir_acc` (เครื่องหมายของ y_pred − y_naive ตรงกับ y_true − y_naive, ไม่นับแถวที่จริงเท่าเดิม), `n`
  - `classification_metrics(y_true: np.ndarray, proba: np.ndarray, baseline_acc: float, threshold: float = 0.5) -> dict` คีย์ `acc, bal_acc, auc` (NaN ถ้ามีคลาสเดียว)`, f1, baseline_acc, p_value, n` · `p_value` = binomtest one-sided (greater) ของจำนวนที่ถูกเทียบ `p0 = max(baseline_acc, 0.5)`

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_set_tick_boundaries():
    assert set_tick(199.5) == 0.5 and set_tick(200) == 1.0 and set_tick(399) == 1.0 and set_tick(400) == 2.0
def test_round_trip_cost_advanc():
    assert round_trip_cost(338) == pytest.approx(2 * (0.00168 + 0.5 / 338))
def test_regression_metrics_naive_gain():
    m = regression_metrics(np.array([101., 99.]), np.array([101., 99.5]), np.array([100., 100.]))
    assert m["mae"] == 0.25 and m["mae_naive"] == 1.0 and m["mae_gain"] == 0.75 and m["dir_acc"] == 1.0
def test_classification_p_value_is_small_for_perfect():
    y = np.array([1, 0] * 50); m = classification_metrics(y, y.astype(float), baseline_acc=0.5)
    assert m["acc"] == 1.0 and m["p_value"] < 1e-10
def test_non_overlapping_every_15():
    assert non_overlapping(pd.Series(range(60)), 15).sum() == 4
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน** · **Step 4: รันให้ผ่าน** (5 passed)
- [ ] **Step 5: Commit** — `git commit -m "feat(intraday): metrics and SET trading costs"`

---

### Task 7: Dataset + โมเดล ML + walk-forward runner

**ทำอะไร/ทำไม:** รวม feature/target/วันที่ เป็นชุดเดียว แล้ววนทุก fold: ขั้นเลือก (model, W) บน val → refit → ทาย test · baseline อยู่ในตัวเลือกด้วย ถ้า baseline ชนะบน val ก็ใช้ baseline (ซื่อตรง ไม่บังคับให้ใช้โมเดล) · เก็บผลทาย **ทั้งวัน val และวัน test** เพราะ Task 4 ต้องใช้ val เลือกกลยุทธ์

**Files:** Create `intraday/dataset.py`, `intraday/ml/__init__.py`, `intraday/ml/models.py`, `intraday/wfv.py` · Test `tests/test_wfv_ml.py`

**Interfaces:**
- Consumes: `to_minute_grid`, `make_targets`, `build_features`, `make_folds`, `Fold`
- Produces:
  - `@dataclass class Dataset: ticker: str; interval: str; frame: pd.DataFrame; images: dict[str, np.ndarray]` — `frame` มี `FEATURE_NAMES` + `close, date, segment, minute, decision_minute, y_price, y_ret, y_up, y_even`, ตัดแถวที่ target หรือ feature เป็น NaN แล้ว · `images` ว่างจนถึง Task 9
  - `build_dataset(ticker: str, interval: str = "1m", horizon: int = HORIZON, image_kinds: tuple[str, ...] = (), first_day: date | None = None) -> Dataset` (`first_day` ใช้ตัด 5m ให้เหลือเฉพาะวันที่ 1m มี ใน Task 14 ชุด B)
  - `TASK_TARGET = {"price": "y_ret", "direction": "y_up", "evenodd": "y_even"}`
  - `class Learner(Protocol): def fit(self, X, y) -> "Learner"; def predict(self, X) -> np.ndarray` (price → ผลตอบแทนที่ทาย, direction/evenodd → P(class=1))
  - `make_learner(name: str, task: str) -> Learner` ชื่อที่รองรับ:
    - ทุก task: `"hgb"` = `HistGradientBoostingRegressor/Classifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=50, l2_regularization=1.0, random_state=0)`
    - price: `"naive"` (ทาย 0), `"ridge"` (`StandardScaler` + `Ridge(alpha=10)`)
    - direction/evenodd: `"majority"` (ทายสัดส่วนคลาส 1 ใน train), `"logreg"` (`StandardScaler` + `LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)`)
    - evenodd: `"persist_parity"` (ทาย `parity_now`)
    - classifier ตัวไหนเจอ y คลาสเดียวใน train → ทำตัวเป็น `majority`
  - `ML_MODELS = {"price": ("naive","ridge","hgb"), "direction": ("majority","logreg","hgb"), "evenodd": ("majority","persist_parity","logreg","hgb")}`
  - `run_wfv(ds: Dataset, task: str, family: str = "ml", models: tuple[str, ...] | None = None, window_grid: tuple | None = None, test_from: date | None = None, extra_cols: tuple[str, ...] = ()) -> pd.DataFrame` (`window_grid=None` → `WINDOW_GRID[ds.interval]` · `extra_cols` = คอลัมน์เพิ่มจาก `ds.frame` ที่ต่อท้าย `FEATURE_NAMES` ใช้ใน Task 15/16) คอลัมน์: `ticker, interval, family, task, split ("val"|"test"), fold_test_day, datetime, minute, decision_minute, close, model, window ("1"|"3"|"5"|"8"|"20"|"40"|"all"), y_true, y_pred, y_price, selected (bool)` — แถว `split="test"` มีครบทุก (model, W) เพื่อทำ "ตาราง W" (Task 13) โดย `selected=True` เฉพาะคู่ที่ val เลือก · แถว `split="val"` เป็นผลของคู่ที่ถูกเลือก (ใช้ใน Task 4) · loss ที่ใช้เลือก: price = MAE ของผลตอบแทน, direction/evenodd = log-loss (clip 1e-6)
  - `family="cnn"` เรียก `make_cnn_learner` (Task 10) และใช้ `ds.images[kind]` แทนตาราง feature

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_single_class_train_falls_back_to_majority():
    X = np.zeros((20, 17)); y = np.zeros(20)
    assert (make_learner("logreg", "direction").fit(X, y).predict(X) == 0).all()

def test_naive_and_persist_parity():
    X = pd.DataFrame(np.zeros((3, 17)), columns=FEATURE_NAMES); X["parity_now"] = [1., 0., 1.]
    assert (make_learner("naive", "price").fit(X, np.ones(3)).predict(X) == 0).all()
    assert list(make_learner("persist_parity", "evenodd").fit(X, np.ones(3)).predict(X)) == [1., 0., 1.]

def test_run_wfv_shapes_and_no_test_leak(synthetic_dataset):   # fixture: 12 วัน, y_ret = 0.5*ret_1 + noise
    out = run_wfv(synthetic_dataset, "price")
    test = out[out.split == "test"]
    assert set(test.fold_test_day) == set(synthetic_dataset.frame.date.unique()[9:])
    assert set(test.window) == {"1", "3", "5", "8", "all"} and test.selected.any()
    sel = test[test.selected]
    assert sel.groupby("fold_test_day")[["model", "window"]].nunique().max().max() == 1
    assert (out[out.split == "val"].fold_test_day > out[out.split == "val"].datetime.dt.date).all()

def test_run_wfv_learns_signal(synthetic_dataset):
    out = run_wfv(synthetic_dataset, "price"); sel = out[(out.split == "test") & out.selected]
    assert set(sel.model) <= {"ridge", "hgb"}          # สัญญาณสังเคราะห์ชัด baseline ต้องแพ้
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน `dataset.py`, `ml/models.py`, `wfv.py`** · **Step 4: รันให้ผ่าน** (4 passed)
- [ ] **Step 5: Commit** — `git commit -m "feat(intraday): ML learners and walk-forward runner"`

---

### Task 8: รัน Task 1-3 สาย ML + summary แต่ละ task

**ทำอะไร/ทำไม:** แยก entry point ต่อ task ตามโครงเดิมของโปรเจกต์ · แต่ละ task เขียน predictions + summary + กราฟของตัวเอง

**Files:**
- Create: `intraday/report.py`, `tasks/task1_price/run.py`, `tasks/task2_direction/run.py`, `tasks/task3_evenodd/run.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `build_dataset`, `run_wfv`, `regression_metrics`, `classification_metrics`, `non_overlapping`
- Produces:
  - CLI ทุก task: `python tasks/<task>/run.py --family ml|cnn|all [--tickers ...]` เขียน `results/<taskN>/<family>_predictions.csv` (ผลของ `run_wfv` ต่อกันทุก ticker) และ `results/<taskN>/summary.md`
  - `summarize(preds: pd.DataFrame, task: str) -> pd.DataFrame` — 1 แถวต่อ (ticker, family, "selected" หรือ `model@window`) บนแถว test · price ใช้ `regression_metrics` (แปลงผลตอบแทนเป็นราคา: `close * (1 + y_pred)`, naive = `close`) · classification ใช้ `classification_metrics` บนแถว `non_overlapping` โดย `baseline_acc` = majority ของ train (ใช้สัดส่วนจากแถว val ของ fold นั้นเป็นค่าประมาณ) และสำหรับ evenodd = max(majority, persist_parity acc) · มีคอลัมน์ `tie_rate` (สัดส่วน y_price == close) ทุก task
  - `write_summary(table: pd.DataFrame, task: str, path: Path) -> None` (ตาราง markdown + คำอธิบาย 2-3 บรรทัดว่า task นี้ถามอะไร)
  - `plot_task1_day(preds, ticker, day, path)` (ราคาจริง vs ทาย 1 วัน test), `plot_confusion(preds, ticker, path)` (task 2/3)

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_summarize_price_has_naive_comparison(fake_price_preds):
    t = summarize(fake_price_preds, "price")
    assert {"mae", "mae_naive", "mae_gain", "dir_acc", "tie_rate"} <= set(t.columns)
    assert "selected" in set(t.row)
def test_summarize_classification_uses_non_overlapping(fake_dir_preds):   # 300 แถว/วัน, minute 0..299
    t = summarize(fake_dir_preds, "direction")
    assert t.loc[t.row == "selected", "n"].iloc[0] == 20 * fake_dir_preds.fold_test_day.nunique()
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน `report.py` + 3 run.py** · **Step 4: รันให้ผ่าน** (2 passed)
- [ ] **Step 5: รันจริงสาย ML**

Run: `for t in task1_price task2_direction task3_evenodd; do $PY tasks/$t/run.py --family ml; done`
Expected: ไม่มี error · มี `results/task{1,2,3}/ml_predictions.csv`, `summary.md`, PNG · แถว test ครอบคลุม 9 วัน × 2 หุ้น · บันทึกเวลาที่ใช้ (คาดว่า < 5 นาที)

- [ ] **Step 6: ตรวจตัวเลขก่อน commit** — เปิด `results/task1/summary.md`: `mae_naive` ต้องเท่ากับ MAE ของ "ราคาเท่าเดิม" ที่คำนวณมือจาก CSV (สุ่ม 1 วัน) · `tie_rate` ของ task 2 ต้อง > 0
- [ ] **Step 7: Commit** — `git add intraday/report.py tasks/ tests/ results/ && git commit -m "feat(tasks): ML runs for tasks 1-3"`

---

### Task 9: แปลงข้อมูลเป็นภาพ (CNN input)

**ทำอะไร/ทำไม:** CNN 2D ต้องการภาพ · ทำ 2 แบบ: `candle` (ตาม Jiang-Kelly-Xiu: กราฟแท่งเทียน+volume) และ `cwt` (spectrogram แบบที่อาจารย์สอน) · 1 นาที = 1 ภาพ จาก 64 นาทีล่าสุด · ต้องพิสูจน์ว่าภาพของนาที t ไม่เปลี่ยนเมื่อแก้ข้อมูลอนาคต

**Files:** Create `intraday/cnn/__init__.py`, `intraday/cnn/imaging.py` · Modify `intraday/dataset.py` (เติม `images`) · Test `tests/test_imaging.py`

**Interfaces:**
- Consumes: grid (`open high low close volume`), `CNN_LOOKBACK=64`
- Produces:
  - `candle_image(ohlcv: np.ndarray) -> np.ndarray` — input (32, 5) = 32 นาทีล่าสุด (candle ใช้ 32 นาที, cwt ใช้ 64 ผลตอบแทน = `CNN_LOOKBACK`), output `uint8` (64, 64): 2 คอลัมน์พิกเซลต่อแท่ง, แถวบน 52 แถวเป็นราคา (สเกล min low–max high ของหน้าต่าง, ไส้เทียน high-low คอลัมน์ซ้าย, ตัวเทียน open-close เต็ม 2 คอลัมน์), แถวล่าง 12 แถวเป็น volume (สเกลตาม max ของหน้าต่าง) · ค่า 0/255
  - `cwt_image(close: np.ndarray) -> np.ndarray` — input (65,) ราคาปิด → log return 64 ค่า → z-score ในหน้าต่าง → convolve กับ Ricker wavelet ความกว้าง 1..32 (เขียนเองด้วย numpy, `mode="same"`) → |ค่า| → `float32` (32, 64)
  - `build_images(grid: pd.DataFrame, kind: str) -> np.ndarray` shape (len(grid), 1, H, W) `float32`, แถวที่ประวัติไม่พอ = NaN · ใช้ประวัติ grid ข้ามพักเที่ยง/ข้ามวันได้ (อดีตทั้งหมด) · นับเป็น **แท่ง** ไม่ใช่นาที ภาพขนาดเท่าเดิมทุก interval (5m: candle 32 แท่ง = 160 นาที, cwt 64 แท่ง = 320 นาที) จึงใช้ `SmallCNN` ตัวเดิมได้
  - `build_dataset(..., image_kinds=("candle","cwt"))` เติม `ds.images[kind]` เรียงตรงกับ `ds.frame` (ตัดแถว NaN ร่วมกัน)

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_candle_image_shape_and_values():
    img = candle_image(np.tile([10, 11, 9, 10.5, 100], (32, 1)))
    assert img.shape == (64, 64) and img.dtype == np.uint8 and set(np.unique(img)) <= {0, 255}
def test_cwt_image_shape():
    assert cwt_image(100 + np.cumsum(np.random.default_rng(0).normal(size=65))).shape == (32, 64)
@pytest.mark.parametrize("kind", ["candle", "cwt"])
def test_images_are_causal(grid_two_days, kind):
    a = build_images(grid_two_days, kind); t = 300
    g = grid_two_days.copy(); g.iloc[t + 1:, :5] *= 1.7
    b = build_images(g, kind)
    np.testing.assert_allclose(a[:t + 1], b[:t + 1], atol=1e-9, equal_nan=True)
def test_first_rows_without_history_are_nan(grid_two_days):
    assert np.isnan(build_images(grid_two_days, "cwt")[:64]).all()
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน `imaging.py` + แก้ `dataset.py`** · **Step 4: รันให้ผ่าน** (5 passed)
- [ ] **Step 5: บันทึกภาพตัวอย่าง** — `$PY -c "..."` เซฟ 4 ภาพ (candle/cwt × 2 หุ้น) ไป `results/cnn_image_examples.png` แล้วเปิดดูด้วยตาว่าแท่งเทียนเรียงถูกทาง (ราคาขึ้น = แท่งสูงขึ้นทางขวา)
- [ ] **Step 6: Commit** — `git commit -m "feat(cnn): candle and CWT images with causality test"`

---

### Task 10: โมเดล CNN + learner

**ทำอะไร/ทำไม:** CNN เล็กตามชีท (Conv3x3 → ReLU → MaxPool ×3) · เทรนเร็วบน CPU · normalize ด้วยค่าเฉลี่ย/ส่วนเบี่ยงเบนของชุดเทรนของ fold นั้นเท่านั้น · เฉลี่ย 3 seed ลดความแกว่ง

**Files:** Create `intraday/cnn/model.py`, `intraday/cnn/learner.py` · Test `tests/test_cnn.py`

**Interfaces:**
- Produces:
  - `SmallCNN(in_hw: tuple[int, int])` — `[Conv2d(1→8,3,p=1)→ReLU→MaxPool2d(2)] → [8→16] → [16→16]` → Flatten → Dropout(0.3) → Linear(→1)
  - `class CNNLearner` (ทำตาม `Learner` protocol): `__init__(task: str, seeds: tuple[int, ...] = SEEDS, max_epochs: int = 30, patience: int = 5, batch_size: int = 256, lr: float = 1e-3, weight_decay: float = 1e-3, epochs: int | None = None)` · `fit(X, y, X_val=None, y_val=None)`: ถ้ามี val ใช้ early stopping แล้วเก็บ `best_epoch_` (ค่ามัธยฐานข้าม seed), ถ้าไม่มี val ใช้ `epochs` คงที่ · `predict(X)` เฉลี่ยข้าม seed (price = ผลตอบแทน, อื่น ๆ = sigmoid) · price: target คูณ 1e4 (bps) loss `SmoothL1Loss`, คืนค่าหาร 1e4 · direction/evenodd: `BCEWithLogitsLoss(pos_weight=N_neg/N_pos)` · `torch.manual_seed(seed)` + `torch.set_num_threads(4)`
  - `make_cnn_learner(name: str, task: str, **kw) -> Learner` — `name` คือชนิดภาพ `"candle"|"cwt"`; baseline ชื่อเดิม (`naive`, `majority`, `persist_parity`) ส่งต่อไป `make_learner`
  - env `CNN_QUICK=1` → `seeds=(0,)`, `max_epochs=2` (ใช้ใน test และตรวจ pipeline)
- Modify `intraday/wfv.py`: `family="cnn"` → `CNN_MODELS = {"price": ("naive","candle","cwt"), "direction": ("majority","candle","cwt"), "evenodd": ("majority","persist_parity","candle","cwt")}` · ขั้นเลือกใช้ seed เดียว (`seeds=(0,)`) เพื่อประหยัดเวลา · ขั้น refit ใช้ 3 seed และ `epochs=best_epoch_`

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_small_cnn_output_shape_and_size():
    m = SmallCNN((64, 64)); assert m(torch.zeros(2, 1, 64, 64)).shape == (2, 1)
    assert sum(p.numel() for p in m.parameters()) < 10_000
def test_cnn_learner_learns_trivial_pattern(monkeypatch):
    monkeypatch.setenv("CNN_QUICK", "0")
    rng = np.random.default_rng(0); X = rng.normal(size=(400, 1, 32, 64)).astype("float32")
    y = (X[:, 0, :16].mean(axis=(1, 2)) > 0).astype(float)          # ภาพครึ่งบนสว่าง = 1
    lr = CNNLearner("direction", seeds=(0,), max_epochs=15).fit(X[:300], y[:300], X[300:], y[300:])
    assert ((lr.predict(X[300:]) > 0.5) == y[300:]).mean() > 0.8
def test_cnn_quick_mode_runs_wfv(synthetic_dataset_with_images, monkeypatch):
    monkeypatch.setenv("CNN_QUICK", "1")
    out = run_wfv(synthetic_dataset_with_images, "direction", family="cnn")
    assert set(out.family) == {"cnn"} and (out.split == "test").any()
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน** · **Step 4: รันให้ผ่าน** (3 passed)
- [ ] **Step 5: Commit** — `git commit -m "feat(cnn): SmallCNN learner wired into walk-forward"`

---

### Task 11: รัน Task 1-3 สาย CNN

**ทำอะไร/ทำไม:** ใช้ runner และ summary เดิม เปลี่ยนแค่ `--family cnn` · รันนาน จึงแยก task ออกมา

**Files:** ไม่มีไฟล์โค้ดใหม่ (ถ้า Task 8 ทำ `--family` ถูก) · Output `results/task{1,2,3}/cnn_predictions.csv`, `summary.md` อัปเดต

- [ ] **Step 1: ตรวจ pipeline แบบเร็ว** — Run: `CNN_QUICK=1 $PY tasks/task2_direction/run.py --family cnn --tickers ADVANC` · Expected: จบไม่มี error ภายในไม่กี่นาที
- [ ] **Step 2: รันจริง (background)** — Run: `for t in task1_price task2_direction task3_evenodd; do $PY tasks/$t/run.py --family cnn; done 2>&1 | tee results/cnn_run.log` · Expected: จบโดยไม่มี error · ประมาณการ: 3 task × 2 หุ้น × 9 fold × (10 การเทรนตอนเลือก = 5 W × 2 ชนิดภาพ + 3 ตอน refit) ≈ 700 รอบ · บันทึกเวลาจริงใน log
- [ ] **Step 3: ตรวจ** — `summary.md` แต่ละ task มีแถว `cnn` ข้าง `ml` · ถ้า CNN ถูกเลือกเป็น baseline บน val เกือบทุก fold ให้เขียนไว้ในหมายเหตุตามจริง (ไม่จูนบน test)
- [ ] **Step 4: Commit** — `git add results/ && git commit -m "results: CNN runs for tasks 1-3"`

---

### Task 12: Task 4 จำลองเทรด

**ทำอะไร/ทำไม:** แปลงผลทายเป็นคำสั่งซื้อขายจริงแบบ long-only · เลือกกลยุทธ์/เกณฑ์บนวัน val ของแต่ละ fold ด้วย **กำไรสุทธิหลังค่าธรรมเนียม** (มี "ไม่เทรด" เป็นตัวเลือก) แล้วใช้กับวัน test ครั้งเดียว (แก้ข้อ 2.3 ใน `TASK4_PLAN.md`)

**Files:** Create `intraday/trading.py`, `tasks/task4_trading/run.py` · Test `tests/test_trading.py`

**Interfaces:**
- Consumes: `results/task1/<family>_predictions.csv`, `results/task2/<family>_predictions.csv` (แถว `selected` ของ test + แถว val), `round_trip_cost`
- Produces:
  - `signals_frame(t1: pd.DataFrame, t2: pd.DataFrame) -> pd.DataFrame` join ด้วย `(ticker, split, fold_test_day, datetime)` → คอลัมน์ `close, y_price, pred_ret, p_up, minute, segment`
  - `STRATEGIES`: `no_trade` · `open_to_close` (ซื้อนาทีแรกของวัน ขายนาทีสุดท้ายที่มี label หรือ 16:29) · `t1_hurdle(k)` เข้าเมื่อ `pred_ret ≥ k × round_trip_cost(close)` · `t2_prob(p)` เข้าเมื่อ `p_up ≥ p` · `t1_and_t2(k, p)` · กริด `k ∈ {1.0, 1.25, 1.5}`, `p ∈ {0.55, 0.60, 0.65}`
  - `backtest_day(sig: pd.DataFrame, rule: Callable[[pd.Series], bool], horizon: int = HORIZON) -> pd.DataFrame` — ถือได้ทีละ 1 สถานะ: เข้าที่ `close` นาที t ออกที่ `y_price` (t+15) · ระหว่างถือไม่เปิดใหม่ เข้าใหม่ได้ตั้งแต่นาทีที่ออก · คืนตารางเทรด `entry_time, entry, exit, gross, cost, net` (`net = exit/entry − 1 − round_trip_cost(entry)`)
  - `select_and_test(sig: pd.DataFrame) -> pd.DataFrame` — ต่อ (ticker, fold): เลือกกลยุทธ์ที่ net รวมบน val สูงสุด (เสมอกัน → เทรดน้อยกว่า) แล้วรันบน test → 1 แถวต่อ fold: `strategy, params, val_net, test_net, n_trades, wins`
  - `summarize_trading(per_fold: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame` ต่อ (ticker, family): `total_net` (ทบต้นรายวัน), `n_trades`, `win_rate`, `avg_net_per_trade`, `max_drawdown`, `days_traded` เทียบแถว `no_trade` และ `open_to_close`
  - CLI `python tasks/task4_trading/run.py --family ml|cnn|all` → `results/task4/{family}_trades.csv`, `per_fold.csv`, `summary.md`, `equity_<ticker>.png`

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_cost_makes_small_move_a_loss():
    sig = _sig(close=[338.0], y_price=[339.0], pred_ret=[0.01], p_up=[0.9])
    tr = backtest_day(sig, lambda r: True)
    assert tr.net.iloc[0] == pytest.approx(339 / 338 - 1 - round_trip_cost(338))
    assert tr.net.iloc[0] < 0
def test_one_position_at_a_time():
    sig = _sig_minutes(n=30, close=100.0, y_price=101.0)             # สัญญาณทุกนาที
    assert len(backtest_day(sig, lambda r: True)) == 2               # นาที 0 และ 15
def test_no_trade_selected_when_everything_loses(losing_val_and_test):
    pf = select_and_test(losing_val_and_test)
    assert (pf.strategy == "no_trade").all() and (pf.test_net == 0).all()
def test_selection_never_reads_test_rows(val_good_test_bad):
    pf = select_and_test(val_good_test_bad)      # val ชอบ t2_prob(0.55), test ขาดทุน
    assert (pf.strategy == "t2_prob").all() and (pf.test_net < 0).all()
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน `trading.py` + `run.py`** · **Step 4: รันให้ผ่าน** (4 passed)
- [ ] **Step 5: รันจริง** — Run: `$PY tasks/task4_trading/run.py --family all` · Expected: `results/task4/summary.md` มีแถว ML/CNN/no_trade/open_to_close ทั้ง 2 หุ้น
- [ ] **Step 6: Commit** — `git commit -m "feat(task4): intraday long-only backtest with val-selected strategy"`

---

### Task 13: รายงานรวม + ตาราง "ข้อมูลใกล้ vs ไกล" + run_all

**ทำอะไร/ทำไม:** รวมผลทุก task ในหน้าเดียว และตอบคำถามหลักของรอบนี้ด้วยตัวเลข: เทรนจาก 1/3/5/8 วันล่าสุดดีกว่าใช้ข้อมูลทั้งหมดไหม

**Files:** Create `tasks/run_all.py` · Modify `intraday/report.py` (เพิ่ม `window_study`, `write_report`) · Test `tests/test_report.py` (เพิ่ม)

**Interfaces:**
- Produces:
  - `window_study(preds: pd.DataFrame, task: str) -> pd.DataFrame` — จากแถว test ทั้งหมด (ไม่ใช่แค่ selected): ต่อ (ticker, family, model ที่ไม่ใช่ baseline, window) คำนวณ metric หลัก (price: `mae_gain`, อื่น ๆ: `acc − baseline_acc`) + นับว่า window ไหนถูก val เลือกบ่อยสุด
  - `write_report(results_dir: Path = RESULTS_DIR) -> Path` → `results/REPORT.md`: (1) ตารางสรุป Task 1-4 ML vs CNN vs baseline (2) ตาราง window study (3) จำนวนวัน/แท่ง/ช่วงวันที่ที่ใช้ (4) ข้อจำกัด: วัน test 9 วัน, label ซ้อนกัน, ไม่มี order book, ข้อมูลอาจดีเลย์ (5) กราฟ `results/window_study.png`
  - `tasks/run_all.py [--family ml|cnn|all] [--skip-fetch]` — fetch (ถ้าไม่ skip) → task 1-3 → task 4 → `write_report`

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_window_study_has_all_windows(fake_price_preds_all_windows):
    t = window_study(fake_price_preds_all_windows, "price")
    assert set(t.window) == {"1", "3", "5", "8", "all"} and "times_selected" in t.columns
def test_write_report_creates_file(tmp_path, populated_results_dir):
    p = write_report(populated_results_dir); assert p.exists() and "Window study" in p.read_text()
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน** · **Step 4: รัน test ทั้งหมด**

Run: `$PY -m pytest -v`
Expected: ทุก test ผ่าน

- [ ] **Step 5: รันทั้งระบบ** — Run: `$PY tasks/run_all.py --family all --skip-fetch` · Expected: `results/REPORT.md` มีครบ 5 หัวข้อ
- [ ] **Step 6: อ่านผลแบบซื่อตรง** — ใน REPORT.md เขียนข้อสรุปตามตัวเลขจริง เช่น "Task 1 MAE ดีกว่า naive X บาท (หรือไม่ดีกว่า)", "W ที่ถูกเลือกบ่อยสุดคือ ...", "Task 4 ไม่เทรดชนะ" ถ้าเป็นอย่างนั้น · ห้ามเปลี่ยน config หลังเห็นผล test แล้วรันใหม่เพื่อให้ตัวเลขดีขึ้น
- [ ] **Step 7: Commit + push**

```bash
git add tasks/run_all.py intraday/report.py tests/ results/
git commit -m "feat: combined report and window-length study"
git push origin final
```

---

### Task 14: เทียบแท่ง 1 นาที vs 5 นาที

**ทำอะไร/ทำไม:** ตอบว่าแท่ง 5 นาที (ลด noise + ย้อนได้ 4 เดือน ทำให้ "เทรน 1 เดือน" ได้จริง) ดีกว่า 1 นาทีไหม · ตามกติกา Design ข้อ 7: รัน A = 1m (ผลจาก Task 8/11), B = 5m เฉพาะวันที่ 1m มี (`first_day=2026-09-28`, W grid ของ 1m), C = 5m ทุกวัน (W grid ของ 5m) · ทุกชุดใช้วัน test ตั้งแต่ `TEST_FROM` และเทียบเฉพาะจุดตัดสินใจที่ตรงกัน

**Files:** Create `intraday/compare.py` · Modify `tasks/task{1,2,3}_*/run.py` (เพิ่ม `--interval 1m|5m` และ `--days same|all`), `intraday/report.py` (หัวข้อ "1m vs 5m" ใน REPORT.md) · Test `tests/test_compare.py`

**Interfaces:**
- run.py: `--interval 5m --days same` → `results/<taskN>/<family>_5m_same_predictions.csv` · `--interval 5m --days all` → `<family>_5m_all_predictions.csv` · 1m คงชื่อเดิม `<family>_predictions.csv` (Task 12 อ่านไฟล์เดิมได้)
- `align_decisions(preds: dict[str, pd.DataFrame]) -> pd.DataFrame` — รับ {"A": ..., "B": ..., "C": ...} (เฉพาะแถว test + selected) คืนแถวที่ `(ticker, fold_test_day, decision_minute)` มีครบทุกชุด
- `interval_study(aligned: pd.DataFrame, task: str) -> pd.DataFrame` ต่อ (ticker, family, setup): metric หลักเหมือน `summarize` บนแถวที่จับคู่แล้ว + `days_better_than_A` (นับวัน test ที่ชุดนั้นดีกว่า A) + p-value แบบ sign test รายวัน

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_align_keeps_only_common_decisions():
    a = _preds(decision_minute=range(0, 30))                    # 1m: ทุกนาที
    c = _preds(decision_minute=range(4, 30, 5))                 # 5m: 4, 9, 14, ...
    out = align_decisions({"A": a, "C": c})
    assert sorted(out.decision_minute.unique()) == [4, 9, 14, 19, 24, 29]
def test_5m_close_matches_resampled_1m():                       # ข้อมูลจริง ช่วงที่ทับกัน
    g1 = to_minute_grid(load_bars("KBANK"), 1); g5 = to_minute_grid(load_bars("KBANK", interval="5m"), 5)
    m = g5.join(g1.set_index(["date", "decision_minute"])["close"].rename("c1"), on=["date", "decision_minute"]).dropna()
    assert (m.close == m.c1).mean() > 0.95                      # ต่างได้เล็กน้อยจากแท่งที่ดีเลย์
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน `compare.py` + แก้ run.py** · **Step 4: รันให้ผ่าน** (2 passed)
- [ ] **Step 5: รันจริง** — Run: `for t in task1_price task2_direction task3_evenodd; do for d in same all; do $PY tasks/$t/run.py --family all --interval 5m --days $d; done; done` · Expected: วัน test ของ B และ C = วัน test ของ A
- [ ] **Step 6: เขียนผลแบบซื่อตรง** ใน REPORT.md หัวข้อ "1m vs 5m": A vs B (ขนาดแท่ง) และ B vs C (จำนวนวัน) แยกกัน · ระบุว่าวัน test มีแค่ ~10 วัน
- [ ] **Step 7: Commit** — `git commit -m "feat: 1m vs 5m interval study"`

---

### Task 15: ชั้นฐานระยะยาวแบบ feature + ทดสอบ "ศุกร์เทขาย"

**ทำอะไร/ทำไม:** แพทเทิร์นรายสัปดาห์ต้องใช้ข้อมูลหลายสัปดาห์ ใช้แท่ง 1h ตั้งแต่ 2024 · (1) ตอบตรง ๆ ว่าศุกร์เทขายจริงไหม (2) ใส่สถิติระยะยาวเป็น feature ให้โมเดล 1m/5m แล้วเทียบกับไม่ใส่ · ทุกค่าคำนวณจากข้อมูล **ก่อนวันนั้น** เท่านั้น

**Files:** Create `intraday/longterm.py`, `tasks/longterm_study/run.py` · Modify `intraday/dataset.py` (`build_dataset(..., long_features: bool = False)`), `intraday/cnn/model.py` (`SmallCNN(in_hw, n_extra=0)`: ต่อเวกเตอร์ feature หลัง Flatten ก่อน Linear), `intraday/report.py` · Test `tests/test_longterm.py`

**Interfaces:**
- `session_returns(bars_1h: pd.DataFrame) -> pd.DataFrame` index `(date, segment)`: `ret` (close แท่งสุดท้ายของช่วง / open แท่งแรก − 1), `dow` (0=จันทร์ … 4=ศุกร์), `day_close`
- `LONG_FEATURE_NAMES = ("dow_seg_mean", "dow_seg_t", "seg_mean_20d", "ret_5d", "ret_20d", "is_friday")`
- `long_features(sess: pd.DataFrame, lookback_weeks: int = 52) -> pd.DataFrame` index `(date, segment)`: `dow_seg_mean`/`dow_seg_t` = ค่าเฉลี่ย/ค่า t ของ `ret` ช่วงเดียวกัน วันในสัปดาห์เดียวกัน ใน 52 สัปดาห์ **ก่อน** วันนั้น · `seg_mean_20d` = ค่าเฉลี่ย `ret` ช่วงเดียวกัน 20 วันทำการก่อนหน้า · `ret_5d`/`ret_20d` = ผลตอบแทน `day_close` ถึงวันก่อนหน้า · `is_friday`
- `friday_study(sess: pd.DataFrame) -> pd.DataFrame` ต่อ (ticker, segment, year ∈ 2024/2025/2026/รวม): `mean_fri`, `mean_mon_thu`, `n_fri`, `n_other`, `p_welch` (scipy `ttest_ind(equal_var=False)`)
- `build_dataset(..., long_features=True)` join ด้วย `(date, segment)` → `ds.frame` มีคอลัมน์ `LONG_FEATURE_NAMES` · run.py เพิ่ม `--long-features` → ส่ง `extra_cols=LONG_FEATURE_NAMES` · CNN ใช้ `n_extra=len(LONG_FEATURE_NAMES)` · ไฟล์ผลมี suffix `_long`

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_long_features_are_causal(sess_synthetic):            # fixture: 2 ปี, ret สุ่ม
    a = long_features(sess_synthetic); d = sess_synthetic.index.get_level_values(0)[300]
    s2 = sess_synthetic.copy(); s2.loc[s2.index.get_level_values(0) >= d, "ret"] += 0.05
    pd.testing.assert_frame_equal(a.loc[:d], long_features(s2).loc[:d])
def test_dow_seg_mean_matches_manual(sess_synthetic):
    f = long_features(sess_synthetic); key = f.index[-1]
    past = sess_synthetic[(sess_synthetic.index.get_level_values(0) < key[0])
                          & (sess_synthetic.index.get_level_values(1) == key[1])
                          & (sess_synthetic.dow == sess_synthetic.loc[key, "dow"])].tail(52)
    assert f.loc[key, "dow_seg_mean"] == pytest.approx(past.ret.mean())
def test_friday_study_detects_planted_drop(sess_with_friday_drop):   # ศุกร์บ่าย −0.3% ทุกสัปดาห์
    t = friday_study(sess_with_friday_drop)
    row = t[(t.segment == "afternoon") & (t.year == "all")].iloc[0]
    assert row.mean_fri < row.mean_mon_thu and row.p_welch < 0.01
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน** · **Step 4: รันให้ผ่าน** (3 passed)
- [ ] **Step 5: รัน friday study** — Run: `$PY tasks/longterm_study/run.py` → `results/longterm/friday_study.md` + กราฟผลตอบแทนเฉลี่ยตามวันในสัปดาห์ × ช่วง (`dow_profile.png`) · เขียนผลตามจริง (ถ้า p ≥ 0.05 = ไม่พบหลักฐานว่าศุกร์เทขาย)
- [ ] **Step 6: รันโมเดลแบบมีฐาน** — Run: `for t in task1_price task2_direction task3_evenodd; do $PY tasks/$t/run.py --family all --long-features; $PY tasks/$t/run.py --family all --interval 5m --days all --long-features; done` · REPORT.md หัวข้อ "ฐานระยะยาว": มี vs ไม่มี `LONG_FEATURE_NAMES` บนแถว test เดียวกัน
- [ ] **Step 7: Commit** — `git commit -m "feat: long-term base features and Friday study"`

---

### Task 16: Stacking — โมเดลระยะยาวเป็น feature ของโมเดลระยะสั้น

**ทำอะไร/ทำไม:** อีกแบบของ "เอาระยะยาวเป็นฐาน" · โมเดล L (5m, เทรน 20 วัน ≈ 1 เดือน) walk-forward ทุกวันตั้งแต่วันแรกที่มี 1m → ผลทาย OOS ของ L ทุกแถว ใส่เป็น feature ของโมเดล S (1m, W grid เดิม) · หัวใจคือ `p_long` ของวัน x ต้องมาจาก L ที่เทรนด้วยวัน < x เท่านั้น **รวมถึงวันที่อยู่ในชุดเทรนของ S** ไม่งั้น S จะเห็นผลทายที่ "รู้คำตอบแล้ว" และดูดีเกินจริง

**Files:** Create `intraday/stacking.py` · Modify run.py (เพิ่ม `--stack`), `intraday/report.py` · Test `tests/test_stacking.py`

**Interfaces:**
- `long_model_predictions(ticker: str, task: str, family: str = "ml", model: str = "hgb", window: int = 20, test_from: date = date(2026, 9, 28)) -> pd.DataFrame` — `run_wfv` บน 5m ทุกวัน ด้วย `models=("<baseline>", model)`, `window_grid=(window,)` แล้วเก็บแถว `split="test"` ของโมเดลที่ไม่ใช่ baseline (ไม่ใช้แถว selected เพื่อให้ L เป็นตัวเดียวกันทุกวัน)
- `asof_join(frame_1m: pd.DataFrame, long_preds: pd.DataFrame, name: str) -> pd.Series` — ต่อแถว 1m ที่ `(date, decision_minute)` ใช้ผลทาย L ล่าสุดที่ `decision_minute ≤` ของแถวนั้นในวันเดียวกัน · ก่อนแท่ง 5m แรกของวัน → ค่ากลาง (direction/evenodd = 0.5, price = 0.0)
- คอลัมน์ใหม่: `p_long` (task direction, evenodd) หรือ `ret_long` (task price) · run.py `--stack` → `extra_cols=("p_long",)` หรือ `("ret_long",)` · ไฟล์ผล suffix `_stack`

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_long_predictions_are_out_of_sample(long_preds_and_folds):
    preds, folds = long_preds_and_folds
    for f in folds:
        assert all(d < f.test_day for d in f.refit_days)
        assert (preds[preds.fold_test_day == f.test_day].datetime.dt.date == f.test_day).all()
def test_asof_join_never_looks_ahead():
    lp = _long_preds(day="2026-10-01", decision_minute=[4, 9, 14], y_pred=[0.1, 0.2, 0.3])
    fr = _frame_1m(day="2026-10-01", decision_minute=[3, 4, 8, 9, 13])
    assert list(asof_join(fr, lp, "p_long")) == [0.5, 0.1, 0.1, 0.2, 0.2]
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน** · **Step 4: รันให้ผ่าน** (2 passed)
- [ ] **Step 5: รันจริง** — Run: `for t in task1_price task2_direction task3_evenodd; do $PY tasks/$t/run.py --family all --stack; done`
- [ ] **Step 6: REPORT.md หัวข้อ "Stacking"** — ตารางเดียวบนแถว test เดียวกัน: S เปล่า (Task 8/11) · S + feature ระยะยาว (Task 15) · S + `p_long` (Task 16) · L อย่างเดียว (5m W=20) · baseline · เขียนผลตามจริง
- [ ] **Step 7: Commit + push** — `git commit -m "feat: stacking long 5m model into 1m model" && git push origin final`

---

## ลำดับการทำและสิ่งที่ได้ในแต่ละช่วง

| ช่วง | Task | ได้อะไรที่ใช้ได้ทันที |
|---|---|---|
| A. ข้อมูล | 1-2 | ตารางรายนาทีที่เชื่อถือได้ + ข้อมูลสะสมเองทุกวัน |
| B. โครงทดลอง | 3-7 | target, feature, fold รายวัน, metric, runner ที่ใช้ได้ทั้ง ML/CNN |
| C. ผล ML | 8 | ผล Task 1-3 สาย ML ครบ (เร็ว) |
| D. CNN | 9-11 | ผล Task 1-3 สาย CNN |
| E. เทรด + สรุป | 12-13 | Task 4 + REPORT.md + คำตอบเรื่องช่วงข้อมูล |
| F. ความถี่ + ชั้นเวลา | 14-16 | 1m vs 5m · ศุกร์เทขายจริงไหม · ฐานระยะยาวแบบ feature vs stacking |

เมื่อข้อมูลสะสมมากขึ้น (เช่นอีก 1 เดือน = ~40 วัน) รัน `tasks/run_all.py` ใหม่ได้เลย จำนวนวัน test จะเพิ่มเอง ผลจะมีนัยสำคัญทางสถิติมากขึ้นโดยไม่ต้องแก้โค้ด
