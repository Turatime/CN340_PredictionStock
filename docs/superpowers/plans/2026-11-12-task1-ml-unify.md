# Task 1 ML สองหุ้น (ADVANC + KBANK) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** ทำ Task 1 ML ของ ADVANC และ KBANK ด้วย pipeline เดียวกัน: ทดลองความยาวหน้าต่าง train ด้วย 5 fold, เลือก feature ต่อ fold, เทียบโมเดลรวมเซสชันกับโมเดลแยก, ตรวจราคาฐานวัน XD, ล็อก config และตรวจบนช่วงที่ยังไม่แตะ

**Architecture:** แพ็กเกจใหม่ `task1_ml/` ที่ราก repo ใช้ของเดิมจาก `advanc.ml.task1_session` (สร้างแถวข้อมูล, feature, tick size) ซึ่งรับชื่อหุ้นได้อยู่แล้ว (`load_sources(interval, ticker)`) แกนกลางคือ `task1_ml/core.py` (walk-forward ที่จำกัดหน้าต่าง + ปัดเป็น tick) แต่ละการทดลองเป็นสคริปต์ของตัวเองที่เขียนผลลง `task1_ml/results/<การทดลอง>/` ตัวทายสด (`advanc/ml/task1_session/predict.py`, `results/live/config.json`) ไม่แตะ

**Tech Stack:** Python 3.9.6, pandas 2.3.3, numpy 1.26.4, scikit-learn 1.6.1, scipy, matplotlib, pytest (venv `~/.venvs/cn340-cnn`)

**Spec:** `docs/superpowers/specs/2026-11-12-task1-ml-unify-design.md`

## Global Constraints

- ทำบน branch `final` ใน worktree `/Users/timemy/Desktop/CN340/Stock trading final` ห้าม push ห้ามแตะ `main`
- รันทุกคำสั่งจากราก worktree ด้วย `PY=~/.venvs/cn340-cnn/bin/python`
- ห้ามเพิ่มไลบรารีนอก `requirements.txt`
- ห้ามแก้ `advanc/ml/task1_session/results/live/`, `advanc/ml/task1_session/predict.py`, `.github/workflows/`
- ช่วงทดสอบสะอาด: วันเป้าหมาย > `2026-10-28` ห้ามใช้เลือกอะไร (`END_DEV = "2026-10-28"`)
- 1 แถว = 1 วัน × 1 รอบ ความยาวหน้าต่างนับเป็นจำนวนวันเป้าหมายที่ต่างกัน
- metric: RMSE ของราคาที่ปัดเป็น tick แล้ว (บาท) และ `ratio = rmse / naive_rmse` บนวันเดียวกัน
- แถวเทรนของบล็อกที่เริ่มวัน `b` ต้องมี `date < b` เท่านั้น (เทรนใหม่ทุก `STEP = 5` วัน)
- ความถี่แท่ง: `INTERVAL = {"morning": "5m", "afternoon": "15m"}` ทั้งสองหุ้น
- ผู้สมัคร feature: `feature_list(round, tuple(GROUPS[round]))` (เช้า 30 ตัว บ่าย 38 ตัว) เหมือนกันทั้งสองหุ้น
- กติกาเลือกหน้าต่าง: หน้าต่างสั้นที่สุดที่ ratio รวมของตัวหลักที่ดีกว่า ≤ ratio ที่ดีที่สุด + 1 SE (SE = std ของ ratio ต่อ fold ที่จุดดีที่สุด / √5) `None` (ใช้ทั้งหมด) นับว่ายาวที่สุด
- กติกาเลือกโมเดลสุดท้าย: ใช้โมเดลเมื่อ `pooled_ratio < 1 - SE` เท่านั้น ไม่เข้าเกณฑ์ใช้ `naive`
- ทุก commit ลงท้ายด้วย `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## Review Focus

1. หน้าต่างยาวกว่าประวัติที่มีอยู่ก่อนบล็อก: ต้อง raise `ValueError` ไม่เงียบไปเทรนด้วยแถวน้อยกว่าที่บอก (Task 2: `test_window_longer_than_history_raises`)
2. วันที่ feature ว่างของหุ้นหนึ่ง (เช่นวันหยุดฮ่องกง) ทำให้ชุดวันของสองหุ้นไม่เท่ากัน: ต้องประเมินบนวันร่วมเท่านั้น (Task 2: `test_eval_days_common_and_history`)
3. ข้อมูลเทรนของ StepLogit ไม่มีบางคลาส (เช่นไม่มี +3 ในหน้าต่าง 20 วัน): ต้องคำนวณค่าคาดหวังจากคลาสที่มีและไม่ crash (Task 2: `test_step_logit_missing_classes`)
4. การเลือก feature ไม่มีตัวไหนผ่าน 3 ใน 5 fold: ชุดสุดท้ายว่าง ต้องได้ naive พร้อมบันทึก ไม่ crash (Task 4: `test_stable_features_empty_gives_empty`)
5. KBANK ไม่มีวันปันผลในไฟล์ ทำให้วัน XD ดูเหมือนราคาร่วงหนัก: ต้องมีข้อมูลก่อนรันการทดลอง (Task 1: `test_kbank_dividends_present`)

---

### Task 1: ข้อมูล KBANK (แท่งล่าสุด + ปันผล) และตารางวัน XD

**Files:**
- Modify: `data/dividends.csv` (เพิ่มแถว KBANK), `data/KBANK_1h.csv`, `data/KBANK_5m.csv`, `data/KBANK_15m.csv` (ผ่านสคริปต์)
- Create: `task1_ml/__init__.py`, `task1_ml/xd.py`
- Test: `tests/task1_ml/__init__.py`, `tests/task1_ml/test_xd.py`

**Interfaces:**
- Produces: `xd_events(ticker: str) -> pd.DataFrame` คอลัมน์ `ticker, ex_date, dividend, prev_close, xd_open, xd_close, open_drop, close_drop, open_ratio, close_ratio` (drop = prev_close − ราคา, ratio = drop / dividend) และ CLI `python -m task1_ml.xd` เขียน `task1_ml/results/xd/XD.md`

- [ ] **Step 1: ดึงแท่ง KBANK ให้ครอบช่วงหลัง 28 ต.ค.**

Run: `$PY scripts/fetch_intraday.py --tickers KBANK --intervals 1h 5m 15m`
Expected: `tail -1 data/KBANK_15m.csv` เป็นวันทำการล่าสุด ถ้า TradingView ล่ม ให้ลองใหม่ ถ้ายังไม่ได้ให้หยุดและรายงาน (Task 6 ส่วน live ต้องใช้)

- [ ] **Step 2: เพิ่มวันปันผล KBANK ตั้งแต่ 2015 ลง `data/dividends.csv`**

แหล่ง: `https://stockanalysis.com/quote/bkk/KBANK/dividend/` (แหล่งเดียวกับ ADVANC) ใส่ URL ในคอลัมน์ `source` ถ้าแหล่งนี้ใช้ไม่ได้ ใช้ข้อมูลจาก set.or.th และระบุ URL นั้นแทน ห้ามกรอกตัวเลขที่ไม่ได้มาจากแหล่ง ADVANC ตอนนี้มีแค่ตั้งแต่ 2024 ให้เติมย้อนถึง 2015 จากแหล่งเดียวกันด้วย (ข้อมูล 1h ย้อนถึง 2015 และ `adjust_for_dividends` ใช้)

- [ ] **Step 3: เขียนเทสต์ที่ fail**

```python
# tests/task1_ml/test_xd.py
import pandas as pd
from advanc.ml.task1_session.data.dataset import load_dividends
from task1_ml.xd import xd_events

def test_kbank_dividends_present():
    d = load_dividends("KBANK")
    assert len(d) >= 4 and (d > 0).all()

def test_xd_events_advanc_feb_2026():
    e = xd_events("ADVANC").set_index("ex_date")
    row = e.loc[pd.Timestamp("2026-02-27")]
    assert row["dividend"] == 27.41
    assert row["prev_close"] == 404.0 and row["xd_open"] == 379.0 and row["xd_close"] == 380.0
    assert abs(row["open_ratio"] - 25.0 / 27.41) < 1e-9
```

- [ ] **Step 4: รันให้ fail** — `$PY -m pytest tests/task1_ml/test_xd.py -v` Expected: FAIL (`ModuleNotFoundError: task1_ml`)

- [ ] **Step 5: เขียน `xd_events(ticker)` ใน `task1_ml/xd.py`**

อ่านแท่ง 1h ด้วย `load_bars(ticker, "1h")` แล้วใช้ `daily_table` (ไม่ปรับปันผล) หา close วันทำการก่อน ex_date, open และ close ของ ex_date ข้ามเหตุการณ์ที่ไม่มีแท่ง `main()` เขียนตารางทั้งสองหุ้น พร้อมค่ามัธยฐานของ `open_ratio` และ `close_ratio` ต่อหุ้น และบรรทัดอธิบายว่า 0.9 = ปันผลหักภาษี 10% ลง `task1_ml/results/xd/XD.md`

- [ ] **Step 6: รันให้ผ่านและเขียนผล** — `$PY -m pytest tests/task1_ml/test_xd.py -v` PASS แล้ว `$PY -m task1_ml.xd` สร้าง `XD.md`

- [ ] **Step 7: Commit**

```bash
git add data/dividends.csv data/KBANK_1h.csv data/KBANK_5m.csv data/KBANK_15m.csv task1_ml tests/task1_ml
git commit -m "task1_ml: KBANK bars and dividends, XD event table"
```

---

### Task 2: แกนกลาง `task1_ml/core.py`

**Files:**
- Create: `task1_ml/core.py`
- Test: `tests/task1_ml/test_core.py`

**Interfaces:**
- Consumes: `build_dataset`, `load_sources` (`advanc.ml.task1_session.data.dataset`), `feature_list`, `GROUPS` (`...features.build`), `round_to_tick`, `tick_size` (`...evaluation.extra`)
- Produces:
  - ค่าคงที่ `TICKERS = ("ADVANC", "KBANK")`, `ROUNDS = ("morning", "afternoon")`, `INTERVAL`, `END_DEV = "2026-10-28"`, `STEP = 5`, `N_FOLDS = 5`, `CLIP = 3`, `RESULTS = Path(__file__).parent / "results"`
  - `candidates(round_name: str) -> list[str]`
  - `load_frame(ticker: str, round_name: str, features: list[str] | None = None) -> pd.DataFrame` เรียงตาม `date` มีคอลัมน์ `date, close, y_price, y_ret_bps` + feature (`None` = ผู้สมัครทั้งหมด)
  - `eval_days(frames: list[pd.DataFrame], min_history: int = 125, end: str = END_DEV) -> list[pd.Timestamp]` วันที่อยู่ในทุก frame, ≤ end และในทุก frame มี ≥ `min_history` วันก่อนหน้า
  - `make_folds(days: list, n_folds: int = N_FOLDS) -> list[list[pd.Timestamp]]` ก้อนต่อเนื่องเรียงเวลา (`np.array_split`)
  - `make_model(name: str, params: dict | None = None)` ชื่อ `"Ridge"` (Pipeline StandardScaler + `Ridge(alpha=100.0)`), `"RandomForest"` (`RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=10, max_features="sqrt", random_state=0, n_jobs=1)`), `"StepLogit"` (Pipeline StandardScaler + `LogisticRegression(C=0.05, max_iter=2000)`) `params` ทับค่าเริ่มต้นของโมเดลข้างใน
  - `walk_forward(frame: pd.DataFrame, feats: list[str], days: list, model_name: str, window: int | None, params: dict | None = None, step: int = STEP) -> np.ndarray` ราคาที่ปัดเป็น tick แล้วของทุกแถวที่ `date ∈ days` ตามลำดับแถวใน frame (frame ที่ซ้อนสองรอบได้ 2 แถวต่อวัน) `feats == []` คืนราคา naive
  - `scores(y: np.ndarray, pred: np.ndarray, base: np.ndarray) -> dict` คีย์ `rmse, naive_rmse, ratio, n`
  - `fold_table(frame: pd.DataFrame, days: list, folds: list, pred: np.ndarray) -> pd.DataFrame` แถวต่อ fold (`fold` = 1..5) + แถว `fold="all"` คอลัมน์ `fold, rmse, naive_rmse, ratio, n`
  - `one_se(ratios: list[float]) -> float` = `np.std(ratios, ddof=1) / np.sqrt(len(ratios))`
  - `parse_window(w: int | str | None) -> int | None` (`"all"` และ `None` → `None`) ทุกโมดูลที่อ่าน `chosen.json` ใช้ตัวนี้

- [ ] **Step 1: เขียนเทสต์ที่ fail** (`tests/task1_ml/test_core.py`) ใช้ frame สังเคราะห์ 300 วัน คอลัมน์ `date, close=250.0, y_price, y_ret_bps, f1, f2`

```python
def test_walk_forward_ignores_future_rows(): ...
    # ทาย days[100:110] สองครั้ง ครั้งที่สองแก้ y_price/y_ret_bps ของแถว date >= days[100] ให้เพี้ยน
    # assert ผลสองครั้งเท่ากันทุกค่า (บล็อกแรกของ STEP=5) สำหรับ "Ridge", "RandomForest", "StepLogit"
def test_window_drops_old_rows(): ...
    # window=20: แก้ y ของแถวที่เก่ากว่า 20 วันก่อน days[100] แล้วผลของบล็อกแรกต้องเท่าเดิม
def test_window_longer_than_history_raises():
    with pytest.raises(ValueError): walk_forward(frame, ["f1"], days[10:15], "Ridge", window=20)
def test_prices_on_tick_grid(): ...
    # ทุกค่าที่คืนมา p: np.isclose(p / tick_size(p), np.round(p / tick_size(p)))
def test_empty_features_is_naive(): ...
    # walk_forward(frame, [], ...) == frame.close ของวันนั้น
def test_step_logit_missing_classes(): ...
    # y ในหน้าต่างมีแค่ 0 และ +1 ช่อง -> ไม่ error, ราคาอยู่ระหว่าง close และ close + 1 ช่อง
def test_eval_days_common_and_history(): ...
    # frame A มีวัน 0..299, B ขาดวันที่ 150 -> วันที่ 150 ไม่อยู่ในผล, วันแรกของผลมี >= 125 วันก่อนหน้าทั้ง A และ B
def test_make_folds_contiguous():
    f = make_folds(list(range(203)))
    assert len(f) == 5 and sum(map(len, f)) == 203 and all(a[-1] < b[0] for a, b in zip(f, f[1:]))
def test_scores_ratio():
    s = scores(np.array([101., 99.]), np.array([101., 99.]), np.array([100., 100.]))
    assert s["rmse"] == 0 and s["naive_rmse"] == 1 and s["ratio"] == 0
```

- [ ] **Step 2: รันให้ fail** — `$PY -m pytest tests/task1_ml/test_core.py -v` Expected: FAIL (ImportError)

- [ ] **Step 3: เขียน `task1_ml/core.py` ตาม Interfaces**

`walk_forward`: บล็อกละ `step` วันของ `days`, แถวเทรน = แถวที่ `date < block[0]` และอยู่ใน `window` วันที่ต่างกันล่าสุด (`window=None` ใช้ทั้งหมด) ถ้ามีวันเทรน < `window` ให้ raise `ValueError` เป้าหมาย:
- `"Ridge"`, `"RandomForest"`: fit บน `y_ret_bps` แล้ว `round_to_tick(close * (1 + pred / 1e4))`
- `"StepLogit"`: เป้าหมาย `k = clip(round((y_price - close) / tick_size(close)), -CLIP, CLIP)` ทายค่าคาดหวัง `sum(proba * model.classes_)` แล้ว `close + tick * round(expected)` ถ้ามีคลาสเดียวในข้อมูลเทรน ให้ทายคลาสนั้น

- [ ] **Step 4: รันให้ผ่าน** — `$PY -m pytest tests/task1_ml/test_core.py -v` PASS ทุกตัว แล้ว `$PY -m pytest tests -q` ยังผ่านทั้งหมด

- [ ] **Step 5: Commit** — `git add task1_ml/core.py tests/task1_ml/test_core.py && git commit -m "task1_ml: shared walk-forward core with train window and tick rounding"`

---

### Task 3: การทดลองความยาวหน้าต่าง 5 fold

**Files:**
- Create: `task1_ml/window.py`
- Test: `tests/task1_ml/test_window.py`

**Interfaces:**
- Consumes: ทุกอย่างของ Task 2
- Produces:
  - `WINDOWS = [20, 40, 60, 80, 125, None]`, `PRIMARY = ["Ridge", "RandomForest"]`, `REFERENCE = ["StepLogit"]`
  - `run_window_study(ticker: str, round_name: str, days: list, features: list[str] | None = None) -> pd.DataFrame` คอลัมน์ `ticker, round, model, window, fold, rmse, naive_rmse, ratio, n` (`window` เก็บ `"all"` แทน `None`)
  - `pick_window(table: pd.DataFrame) -> dict` คืน `{"window": int | "all", "best_model": str, "best_window": ..., "best_ratio": float, "se": float}` ใช้เฉพาะ `PRIMARY`
  - CLI `python -m task1_ml.window [--tickers ...] [--rounds ...] [--features-from PATH] [--tag NAME] [--jobs N]` เขียน `task1_ml/results/window/<tag>/{TICKER}_{round}.csv`, `{TICKER}_{round}.png`, `chosen.json` (`{ticker: {round: pick_window(...)}}`) (`--tag` ค่าเริ่ม `"all_features"`)
  - `days` ของทุกชุด = `eval_days([load_frame(t, r) for t in TICKERS for r in ROUNDS])` (ชุดวันเดียวกันทั้ง 4 ชุด)

- [ ] **Step 1: เขียนเทสต์ที่ fail สำหรับ `pick_window`**

```python
def test_pick_shortest_within_one_se():
    # Ridge ratio รวม: 20:1.05, 40:0.97, 60:0.95, 80:0.96, 125:0.99, all:1.00 ; ratio ต่อ fold ที่ 60 = [0.90,0.93,0.95,0.97,1.00]
    # SE = std([...], ddof=1)/sqrt(5) ≈ 0.0170 -> เกณฑ์ 0.9670 -> หน้าต่าง 40 (0.97 > 0.9670) ไม่ผ่าน -> เลือก 60
    assert pick_window(table)["window"] == 60
def test_pick_ignores_reference_model():
    # StepLogit ratio 0.50 ที่หน้าต่าง 20 ต้องไม่ถูกเลือก
def test_all_counts_as_longest():
    # "all" กับ 125 ratio เท่ากัน -> เลือก 125
```

- [ ] **Step 2: รันให้ fail** — `$PY -m pytest tests/task1_ml/test_window.py -v` FAIL

- [ ] **Step 3: เขียน `run_window_study`, `pick_window`, `main` และกราฟ** (แกน X = ความยาวหน้าต่าง, แกน Y = ratio รวม, error bar = SE ต่อ fold, เส้นแนวนอนที่ 1.0 = naive, หนึ่งเส้นต่อโมเดล) ใช้ `ProcessPoolExecutor` ตาม `--jobs` ต่อชุด (หุ้น, รอบ)

- [ ] **Step 4: รันให้ผ่าน** — เทสต์ PASS

- [ ] **Step 5: รันจริง** — `$PY -m task1_ml.window --jobs 4` Expected: ได้ไฟล์ CSV/PNG 4 ชุดและ `chosen.json` ใน `results/window/all_features/` จดเวลาที่ใช้ ถ้าเกิน 90 นาทีต่อชุด ให้หยุด ลด `WINDOWS` เป็น `[20, 60, 125, None]` แล้วบอกเจ้าของโปรเจกต์ (ห้ามลดจำนวน fold)

- [ ] **Step 6: Commit** — `git add task1_ml/window.py tests/task1_ml/test_window.py task1_ml/results/window && git commit -m "task1_ml: 5-fold train-window study for ADVANC and KBANK"`

---

### Task 4: เลือก feature ต่อ fold

**Files:**
- Create: `task1_ml/select_features.py`
- Test: `tests/task1_ml/test_select_features.py`

**Interfaces:**
- Consumes: Task 2, `results/window/all_features/chosen.json` (Task 3), `run_selection` จาก `advanc.ml.task1_price.selection.sfs`, `day_folds` จาก `advanc.ml.task1_price.data.splits`
- Produces:
  - `select_in_fold(frame: pd.DataFrame, fold_start: pd.Timestamp, window: int | None) -> list[str]` รัน `run_selection` บนแถว `window` วันล่าสุดก่อน `fold_start` ด้วย `day_folds(..., n_folds=3)` และ `model_fn=lambda: make_model("Ridge")`
  - `stable_features(picks: list[list[str]], min_folds: int = 3) -> list[str]` ฟีเจอร์ที่ถูกเลือก ≥ `min_folds` fold เรียงตามจำนวนครั้งมากไปน้อย แล้วตามลำดับใน `candidates`
  - CLI `python -m task1_ml.select_features` เขียน `task1_ml/results/features/{TICKER}_{round}.csv` (คอลัมน์ `feature, group, n_folds` ทุกผู้สมัคร), `chosen.json` (`{ticker: {round: [features]}}`) และ `FEATURES.md` (ตาราง "ผู้สมัคร N → เลือก M" ต่อหุ้นต่อรอบ + จำนวน fold ที่ถูกเลือกของแต่ละตัว)

- [ ] **Step 1: เขียนเทสต์ที่ fail**

```python
def test_stable_features_threshold():
    picks = [["a","b"], ["a"], ["a","c"], ["b"], ["b","a"]]
    assert stable_features(picks) == ["a", "b"]          # a=4, b=3, c=1
def test_stable_features_empty_gives_empty():
    assert stable_features([["a"], ["b"], ["c"], [], []]) == []
def test_select_in_fold_uses_only_rows_before_fold(): ...
    # frame สังเคราะห์ที่ f_leak = y ของอนาคตเฉพาะแถว date >= fold_start (แถวก่อนหน้าเป็น noise)
    # -> "f_leak" ต้องไม่ถูกเลือกแบบได้เปรียบ: แก้ค่า f_leak ของแถว >= fold_start แล้วผลการเลือกต้องเท่าเดิม
```

- [ ] **Step 2: รันให้ fail** — `$PY -m pytest tests/task1_ml/test_select_features.py -v` FAIL

- [ ] **Step 3: เขียนโมดูลตาม Interfaces** (หน้าต่างของแต่ละหุ้น/รอบอ่านจาก `results/window/all_features/chosen.json`) หมายเหตุ: `run_selection` วัดด้วย RMSE ของราคาที่ยังไม่ปัด (การตัดสินใจของผู้วางแผน: ใช้โค้ดเดิมที่ทดสอบแล้ว ส่วน metric สุดท้ายทุกตารางปัดแล้ว) ให้เขียนข้อนี้ลง `FEATURES.md`

- [ ] **Step 4: รันให้ผ่าน** — เทสต์ PASS

- [ ] **Step 5: รันจริงแล้วตรวจหน้าต่างซ้ำด้วย feature ที่เลือก**

Run: `$PY -m task1_ml.select_features` แล้ว `$PY -m task1_ml.window --features-from task1_ml/results/features/chosen.json --tag selected --jobs 4`
Expected: มี `results/features/` ครบ และ `results/window/selected/chosen.json` ถ้าหน้าต่างที่เลือกต่างจาก `all_features` ให้บันทึกทั้งสองค่าใน `FEATURES.md` และใช้ค่าจาก `selected` ในขั้นต่อไป ชุดใดที่ feature ว่าง ให้เขียนว่า "ไม่มี feature เสถียร ใช้ naive"

- [ ] **Step 6: Commit** — `git add task1_ml/select_features.py tests/task1_ml/test_select_features.py task1_ml/results/features task1_ml/results/window/selected && git commit -m "task1_ml: per-fold feature selection and window recheck"`

---

### Task 5: โมเดลรวมเซสชัน เทียบกับโมเดลแยก

**Files:**
- Create: `task1_ml/unified.py`
- Test: `tests/task1_ml/test_unified.py`

**Interfaces:**
- Consumes: Task 2, `results/features/chosen.json`, `results/window/selected/chosen.json`
- Produces:
  - `SHARED_BASE = HIST + ["dow"]` (จาก `features.build`) ฟีเจอร์ที่ความหมายเดียวกันสองรอบ: เช้าชื่อ `x` บ่ายชื่อ `"h_" + x` (`dow` ชื่อเดียวกัน)
  - `stack_rows(morning: pd.DataFrame, afternoon: pd.DataFrame, m_feats: list[str], a_feats: list[str]) -> tuple[pd.DataFrame, list[str]]` คืน frame ที่มี 2 แถวต่อวัน คอลัมน์ `date, round, session (0 เช้า / 1 บ่าย), close, y_price, y_ret_bps` + ฟีเจอร์ และรายชื่อฟีเจอร์ที่ใช้:
    - `morning` และ `afternoon` เป็น frame จาก `load_frame(ticker, round)` ที่มีผู้สมัครทั้งหมด (คอลัมน์ฟีเจอร์ร่วมจึงมีครบทั้งสองรอบ)
    - ฟีเจอร์ร่วม: ชื่อกลาง `s__<x>` เมื่อ `x ∈ SHARED_BASE` และ (`x` อยู่ใน `m_feats` หรือ `"h_"+x` อยู่ใน `a_feats`) ค่าของแถวเช้ามาจาก `x` ค่าของแถวบ่ายมาจาก `"h_"+x`
    - ฟีเจอร์เฉพาะรอบ: `m__<x>` (0 บนแถวบ่าย), `a__<x>` (0 บนแถวเช้า) เท่ากับ interaction session × feature ตามสเปก
    - `session`
    - เก็บเฉพาะวันที่มีครบทั้งสองแถว
  - `compare(ticker: str, days: list, folds: list) -> pd.DataFrame` คอลัมน์ `ticker, round, model, approach ("separate"/"unified"), fold, rmse, naive_rmse, ratio, n` สำหรับ `PRIMARY` ทั้งสอง หน้าต่างโมเดลรวม = ค่ามากกว่าระหว่างสองรอบ (`"all"` ชนะทุกค่า)
  - CLI `python -m task1_ml.unified` เขียน `task1_ml/results/unified/COMPARE.md` + `compare.csv` พร้อมคำตัดสินต่อหุ้นต่อรอบ: "รวมดีกว่า" เมื่อ ratio รวม unified < separate − SE ของผลต่างต่อ fold ไม่งั้น "คงโมเดลแยก"

- [ ] **Step 1: เขียนเทสต์ที่ fail**

```python
def test_stack_rows_blocks_are_zero_on_other_session(): ...
    # แถว session==0 มี a__* == 0 ทุกคอลัมน์, แถว session==1 มี m__* == 0
def test_stack_rows_shared_columns_take_own_round(): ...
    # s__ret_1d ของแถวเช้า = ret_1d ของ morning frame, ของแถวบ่าย = h_ret_1d ของ afternoon frame
def test_stack_rows_two_rows_per_day(): ...
    # ทุก date มีพอดี 2 แถว (session 0 และ 1), วันที่มีแค่รอบเดียวถูกตัด
def test_unified_window_is_max(): ...
    # {"morning": 40, "afternoon": "all"} -> None ; {"morning": 40, "afternoon": 60} -> 60
```

- [ ] **Step 2: รันให้ fail** — `$PY -m pytest tests/task1_ml/test_unified.py -v` FAIL

- [ ] **Step 3: เขียนโมดูลตาม Interfaces** ใช้ `walk_forward` เดิม (window นับเป็นวัน แถวเทรนทั้งสองรอบต้อง `date < block[0]` ซึ่งเข้มกว่าสเปกเล็กน้อย: ไม่ใช้แถวเช้าของวันเดียวกันตอนทายบ่าย บันทึกเป็นการตัดสินใจของผู้วางแผนใน `COMPARE.md`)

- [ ] **Step 4: รันให้ผ่าน** — เทสต์ PASS

- [ ] **Step 5: รันจริง** — `$PY -m task1_ml.unified` Expected: `COMPARE.md` มีตารางของ 2 หุ้น × 2 รอบ × 2 โมเดล × 2 แนว และคำตัดสิน

- [ ] **Step 6: Commit** — `git add task1_ml/unified.py tests/task1_ml/test_unified.py task1_ml/results/unified && git commit -m "task1_ml: unified session model vs separate models"`

---

### Task 6: จูน ล็อก config และตรวจบนช่วงที่ยังไม่แตะ

**Files:**
- Create: `task1_ml/final.py`
- Test: `tests/task1_ml/test_final.py`

**Interfaces:**
- Consumes: Task 2-5 (`results/window/selected/chosen.json`, `results/features/chosen.json`, คำตัดสินใน `results/unified/compare.csv`)
- Produces:
  - `GRID = {"Ridge": [{"alpha": a} for a in (1.0, 10.0, 100.0, 1000.0)], "RandomForest": [{"max_depth": d, "min_samples_leaf": l} for d in (2, 3) for l in (5, 10, 20)]}`
  - `tune(frame: pd.DataFrame, feats: list[str], model_name: str, before: pd.Timestamp, window: int | None) -> dict` ค่าใน `GRID` ที่ CV (`day_folds` 3 ก้อน ในแถวหน้าต่างก่อน `before`) ได้ RMSE ราคาปัดต่ำสุด
  - `choose(rows: pd.DataFrame) -> dict` รับตาราง fold ของทุกแขน (`model` รวม `"naive"`) คืน `{"use": ชื่อแขน หรือ "naive", "pooled_ratio", "se"}` ตามกติกา Global Constraints
  - CLI `python -m task1_ml.final` → `task1_ml/results/final/config.json` (`{ticker: {round: {"use", "approach", "window", "features", "pooled_ratio", "se", "fold_ratios"}}}`) และ `FOLDS.md` (ทุกแขนรวม `StepLogit` เป็นตัวอ้างอิงและ `naive`) การจูนทำใหม่ทุกครั้งที่เทรน (ทุก 5 วัน) ภายในหน้าต่าง
  - CLI `python -m task1_ml.final --check-live` → `task1_ml/results/final/LIVE.md`: ใช้ `config.json` ทายทุกวันเป้าหมาย > `END_DEV` ที่มีเฉลย (เทรนใหม่ทุกวัน, `step=1`) รายงาน `rmse, naive_rmse, ratio, n` ต่อหุ้นต่อรอบ พร้อมข้อความว่า n น้อย ผลเป็นแนวโน้ม ห้ามแก้ `config.json` หลังเห็นผลนี้

- [ ] **Step 1: เขียนเทสต์ที่ fail**

```python
def test_choose_requires_beating_naive_by_one_se():
    # Ridge fold ratios [0.95,0.97,0.99,1.01,0.98] pooled 0.98 ; SE = 0.0100 -> 0.98 < 0.9900 -> "Ridge"
    # RandomForest fold ratios [0.90,1.10,0.95,1.05,0.99] pooled 0.99 ; SE ≈ 0.0354 -> ไม่ผ่าน
    assert choose(rows)["use"] == "Ridge"
def test_choose_falls_back_to_naive(): ...
    # ทุกแขนไม่ผ่าน -> "naive"
def test_tune_uses_only_rows_before(): ...
    # แก้ y ของแถว >= before แล้วผลการจูนต้องเท่าเดิม
def test_check_live_only_after_end_dev(): ...
    # วันที่ใช้ใน --check-live ทุกวัน > END_DEV และมี y_price
```

- [ ] **Step 2: รันให้ fail** — `$PY -m pytest tests/task1_ml/test_final.py -v` FAIL

- [ ] **Step 3: เขียนโมดูลตาม Interfaces** (ไม่แก้ `predict.py`: การให้ตัวทายสดส่ง regression ต้องถามเจ้าของโปรเจกต์ก่อน ตามสเปกขั้น 6) แขนที่ลงแข่ง: แยกรอบ `Ridge`, `RandomForest` (จูน) และถ้า Task 5 ตัดสินว่า "รวมดีกว่า" สำหรับหุ้น/รอบนั้น ให้เพิ่มแขนโมเดลรวมของโมเดลนั้น `StepLogit` (ไม่จูน) แสดงในตารางแต่ไม่ลงแข่งใน `choose`

- [ ] **Step 4: รันให้ผ่าน** — เทสต์ PASS

- [ ] **Step 5: รันจริงสองคำสั่ง** — `$PY -m task1_ml.final` แล้ว `$PY -m task1_ml.final --check-live` Expected: `config.json`, `FOLDS.md`, `LIVE.md` ครบ ถ้า KBANK ไม่มีแท่งหลัง 28 ต.ค. (Task 1 Step 1 ไม่สำเร็จ) ให้ `LIVE.md` เขียนว่าไม่มีข้อมูล ไม่ใช่ข้ามเงียบ

- [ ] **Step 6: Commit** — `git add task1_ml/final.py tests/task1_ml/test_final.py task1_ml/results/final && git commit -m "task1_ml: tuned and frozen configs, live-period check"`

---

### Task 7: ตัดสินเรื่องราคาฐานวัน XD

**Files:**
- Modify: `advanc/ml/task1_session/config.py` (เพิ่ม `XD_NET_FACTOR`), `advanc/ml/task1_session/data/dataset.py:96-101`
- Test: `tests/task1_session/test_predict.py::test_morning_xd_base`

**Interfaces:**
- Consumes: `task1_ml/results/xd/XD.md` (Task 1)
- Produces: `XD_NET_FACTOR: float` ใน config (`1.0` = หักปันผลเต็ม, `0.9` = หักปันผลหลังภาษี) `morning_rows` ใช้ `close = base_raw − xd × XD_NET_FACTOR`

- [ ] **Step 1: ตัดสินจาก `XD.md`** เกณฑ์ (ประกาศก่อนดู): ใช้ `0.9` เมื่อเหตุการณ์ที่ปันผล ≥ 5 tick (≥ 5 บาทที่ ADVANC/KBANK ราคา 200-399) ของทั้งสองหุ้นรวมกัน มีมัธยฐาน `open_ratio` อยู่ในช่วง 0.8-0.95 และมีอย่างน้อย 3 เหตุการณ์ ไม่งั้นคง `1.0` เขียนเหตุผลและตัวเลขต่อท้าย `XD.md`

- [ ] **Step 2: แก้เทสต์ให้ตามค่าที่ตัดสิน (ให้ fail ก่อนถ้าเปลี่ยนเป็น 0.9)**

```python
def test_morning_xd_base():
    ...
    assert out["base"] == pytest.approx(day.loc["2026-02-27", "base_raw"] - 27.41 * XD_NET_FACTOR)
```

- [ ] **Step 3: เพิ่ม `XD_NET_FACTOR` ใน config และใช้ใน `dataset.py`** (เฉพาะบรรทัด `rows["close"]` ส่วน `adjust_for_dividends` คงเดิม)

- [ ] **Step 4: รันเทสต์ทั้งหมด** — `$PY -m pytest tests -q` PASS ถ้าค่าเปลี่ยนเป็น 0.9 ให้รัน Task 3-6 ซ้ำเฉพาะรอบเช้า (`--rounds morning`) แล้ว commit ผลใหม่ทับ

- [ ] **Step 5: Commit** — `git add advanc/ml/task1_session/config.py advanc/ml/task1_session/data/dataset.py tests/task1_session/test_predict.py task1_ml/results && git commit -m "task1: XD base uses XD_NET_FACTOR (decided from XD event table)"`

---

### Task 8: Ridge ที่เขียนเอง + เอกสาร

**Files:**
- Create: `task1_ml/ridge_numpy.py`, `task1_ml/README.md`
- Modify: `README.md`, `kbank/README.md`, `data/README.md`, `docs/task1-results.md`
- Test: `tests/task1_ml/test_ridge_numpy.py`

**Interfaces:**
- Produces: `class RidgeNumpy: __init__(self, alpha: float = 1.0)`, `fit(self, X, y) -> "RidgeNumpy"`, `predict(self, X) -> np.ndarray`, คุณสมบัติ `coef_`, `intercept_` สูตร: ลบค่าเฉลี่ยของ X และ y แล้ว `coef_ = solve(XcᵀXc + αI, Xcᵀyc)`, `intercept_ = ȳ − x̄·coef_`

- [ ] **Step 1: เขียนเทสต์ที่ fail**

```python
def test_matches_sklearn_ridge():
    rng = np.random.default_rng(0); X = rng.normal(size=(200, 7)); y = X @ rng.normal(size=7) + rng.normal(size=200)
    for a in (0.1, 10.0, 1000.0):
        mine, ref = RidgeNumpy(a).fit(X, y), Ridge(alpha=a).fit(X, y)
        assert np.allclose(mine.coef_, ref.coef_) and np.isclose(mine.intercept_, ref.intercept_)
        assert np.allclose(mine.predict(X), ref.predict(X))
def test_matches_on_real_rows(): ...
    # load_frame("ADVANC", "afternoon", features=chosen) แถวสุดท้าย 60 วันก่อน END_DEV, หลัง StandardScaler, alpha=100 -> allclose กับ sklearn
```

- [ ] **Step 2: รันให้ fail แล้วเขียน `RidgeNumpy` แล้วรันให้ผ่าน** — `$PY -m pytest tests/task1_ml/test_ridge_numpy.py -v`

- [ ] **Step 3: เขียน `task1_ml/README.md`** ส่วนต่างๆ: วิธีรัน (คำสั่งของ Task 1-6), สรุปผลแต่ละการทดลอง (ตัวเลขคัดจากไฟล์ใน `results/` เท่านั้น พร้อมลิงก์และรูป), ตารางเตรียมตอบคำถามอาจารย์ 5 ข้อในสเปกส่วน 1 (หนึ่งย่อหน้าต่อข้อ ชี้ไปที่ผล) รวมสูตรของ `ret_5d`, `close_loc`, `m_vwap_dist` และ feature ที่ถูกเลือกทุกตัว (อ่านสูตรจาก `features/build.py`) และหัวข้อ tick size (ADVANC และ KBANK ราคา 200-399 = 1.00 บาท)

- [ ] **Step 4: แก้ README ที่ล้าสมัย** `README.md` (Task 2 ส่ง `always_not_up` แล้วตั้งแต่ 9 พ.ย., เพิ่มแถว `task1_ml/`), `kbank/README.md` (ลบ "ยังไม่ได้ทำ" ชี้ไป `task1_ml/` และ `kbank/task1_session/`), `data/README.md` (บอกว่าไฟล์อัปเดตต่อเนื่องหลัง 29 ต.ค. และ KBANK 1h/5m/15m ถูกดึงเพิ่มใน Task 1), `docs/task1-results.md` (เพิ่มหัวข้อ E: `task1_ml` ชี้ไป `task1_ml/README.md`, แก้ลิงก์ branch `feat/kbank-task1-session` เป็นโฟลเดอร์ใน branch นี้)

- [ ] **Step 5: ตรวจสุดท้าย** — `$PY -m pytest tests -q` PASS ทั้งหมด และทุกคำสั่งใน `task1_ml/README.md` รันได้ (อย่างน้อย `--help`)

- [ ] **Step 6: Commit** — `git add task1_ml tests/task1_ml README.md kbank/README.md data/README.md docs/task1-results.md && git commit -m "task1_ml: numpy Ridge check, results README, stale docs updated"`

---

## ลำดับและเวลา

Task 1 → 2 → 3 → 4 → 5 → 6 ต้องเรียงกัน (แต่ละอันใช้ผลอันก่อน) Task 7 ทำหลัง Task 1 ได้เลยแต่ถ้าเปลี่ยนค่าต้องรันรอบเช้าซ้ำ จึงวางไว้หลัง 6 Task 8 ส่วน `RidgeNumpy` ทำขนานได้ทุกเมื่อ

| วัน | Task |
|---|---|
| พฤ 12 พ.ย. | 1, 2, เริ่ม 3 |
| ศ 13 พ.ย. | 3 เสร็จ, 4 |
| ส 14 พ.ย. | 5, 6, 7 |
| อา 15 พ.ย. | 8, ตรวจรอบสุดท้าย |
