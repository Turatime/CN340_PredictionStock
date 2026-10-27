# Intraday เทียบ 1m vs 5m + ฐานระยะยาว + Stacking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** หลังได้ผล 1m และ 5m แยกกันแล้ว ตอบ 4 คำถามด้วยตัวเลข: (1) แท่ง 1m หรือ 5m ดีกว่า และเป็นเพราะขนาดแท่งหรือจำนวนวัน (2) เฉลี่ยผลทายของสองตัวช่วยไหม (3) ศุกร์เทขายจริงไหม และฐานระยะยาวแบบ feature ช่วยไหม (4) เอาโมเดลระยะยาวมาเป็น feature ของโมเดลระยะสั้น (stacking) ช่วยไหม

**Architecture:** ใช้แพ็กเกจ `intraday/` เดิม · เพิ่ม `intraday/compare.py` (จับคู่จุดตัดสินใจ, เฉลี่ยผลทาย), `intraday/longterm.py` (สถิติระยะยาวจากแท่ง 1h), `intraday/stacking.py` (ผลทาย OOS ของโมเดล 5m เป็น feature ของ 1m) · ผลอยู่ `results/compare/` · ทำทีละคำถาม ถ้าข้อ 1-2 พบว่าไม่มีตัวไหนชนะ baseline ให้รายงานแล้วตัดสินใจกับผู้ใช้ก่อนทำข้อ 3-4

**Tech Stack:** เหมือนแผน 1 นาที + scipy `ttest_ind`, `binomtest`

**Spec:** `docs/superpowers/plans/2026-10-27-intraday-1m.md` Design ข้อ 7 (ชั้นเวลาตามคำแนะนำอาจารย์) · ผลจาก `results/1m/` และ `results/5m/`

**ต้องเสร็จก่อนเริ่ม:** แผน `2026-10-27-intraday-1m.md` ทั้งหมด และ `2026-10-27-intraday-5m.md` ทั้งหมด

---

## Design

**ชุดผลที่เทียบ (ทุกชุดใช้ test ตั้งแต่ 2026-10-08 และเฉพาะแถว `selected`):**

| ชุด | ข้อมูล | หน้าต่าง W | ที่มา |
|---|---|---|---|
| A | 1m | 1/3/5/8/all | `results/1m/` (แผน 1m) |
| B | 5m เฉพาะวันที่ 1m มี (ตั้งแต่ 2026-09-28) | 1/3/5/8/all (ชุดเดียวกับ A) | รันใหม่ใน Task 1 |
| C | 5m ทุกวัน (ตั้งแต่ 2026-06-29) | 5/20/40/all | `results/5m/` กรองเหลือวัน ≥ 2026-10-08 |
| AVG | (A + C) / 2 | — | Task 2 |

A vs B = ผลของขนาดแท่ง (ข้อมูลช่วงเดียวกัน หน้าต่างเดียวกัน) · B vs C = ผลของจำนวนวัน

**จับคู่จุดตัดสินใจ:** แท่ง 5m ป้าย 10:00 ปิด 10:04:59 = ข้อมูลเท่าแท่ง 1m ป้าย 10:04 → จับคู่ด้วย `(ticker, fold_test_day, decision_minute)` · target เดียวกัน (+15 นาที)

**ฐานระยะยาว 2 แบบ:**
1. **Feature (Task 3):** สถิติจากแท่ง 1h ตั้งแต่ 2024 (~130+ ศุกร์) คำนวณจากข้อมูล *ก่อนวันนั้น* เท่านั้น ใส่เป็นคอลัมน์เพิ่ม · แพทเทิร์นรายสัปดาห์ต้องมีจำนวนสัปดาห์มาก ความถี่แท่งเล็กลงไม่ได้เพิ่มจำนวนศุกร์
2. **Stacking (Task 4):** โมเดล L (5m, W=20 ≈ 1 เดือน) walk-forward ทุกวันตั้งแต่ 2026-09-28 → ผลทาย OOS ของ L เป็นคอลัมน์ `p_long`/`ret_long` ให้โมเดล 1m · `p_long` ของวัน x ต้องมาจาก L ที่เทรนด้วยวัน < x **รวมวันที่อยู่ในชุดเทรนของโมเดล 1m** ไม่งั้นโมเดล 1m เรียนจากผลทายที่รู้คำตอบแล้ว

ข้อมูลไกลใช้แค่เป็นฐาน/feature ไม่เป็นชุดเทรนหลัก (ตามปัญหาข้อ 1 ในแผน 1m) และต้องมีแถว "ไม่ใส่ฐาน" ไว้เทียบเสมอ

**ข้อจำกัดที่ต้องเขียนในรายงาน:** วัน test ที่ซ้อนกันมีแค่ ~10 วัน (ศุกร์ 1 วัน) ผลต่างระหว่างชุดจะยังไม่มีนัยสำคัญจนกว่าข้อมูล 1m สะสมเพิ่ม

## Global Constraints

- ทุกข้อใน Global Constraints ของแผน 1 นาที
- `COMPARE_TEST_FROM = date(2026, 10, 8)` · `FIRST_1M_DAY = date(2026, 9, 28)` · `STACK_WINDOW = 20` · `LONG_LOOKBACK_WEEKS = 52`
- ไม่แก้ไฟล์ใน `results/1m/` และ `results/5m/` · ผลใหม่อยู่ `results/compare/` และ `results/5m_same/`
- ไม่เลือก/จูนอะไรจากแถว test · การเฉลี่ย (AVG) ใช้น้ำหนัก 0.5/0.5 คงที่

## Review Focus

1. **จับคู่ 1m กับ 5m ผิดนาที** (ใช้ `minute` แทน `decision_minute`) → 5m ได้เปรียบ 4 นาที → `test_align_keeps_only_common_decisions` (Task 2)
2. **feature ระยะยาวรั่วอนาคต** (รวมวันนั้นเองในค่าเฉลี่ย) → `test_long_features_are_causal` (Task 3)
3. **stacking ใช้ผลทาย in-sample** ของ L บนวันเทรนของโมเดล 1m → `test_long_predictions_are_out_of_sample` (Task 4)
4. **as-of join มองไปข้างหน้า** (เอาผลทาย 5m ที่ปิดหลังนาทีนั้น) → `test_asof_join_never_looks_ahead` (Task 4)
5. **ชุด B ใช้วันก่อน 2026-09-28** (ไม่ได้ตัดจริง) ทำให้ A vs B ไม่ใช่การเทียบขนาดแท่งล้วน → `test_first_day_drops_earlier_days` (Task 1)

---

## File Structure

```
Stock trading/
├── intraday/
│   ├── compare.py        # Create: align_decisions, average_predictions, interval_study
│   ├── longterm.py       # Create: session_returns, long_features, friday_study, LONG_FEATURE_NAMES
│   ├── stacking.py       # Create: long_model_predictions, asof_join
│   ├── dataset.py        # Modify: long_features=True, stack=True
│   ├── cnn/model.py      # Modify: SmallCNN(in_hw, n_extra=0)
│   └── report.py         # Modify: write_compare_report
├── tasks/
│   ├── task{1,2,3}_*/run.py   # Modify: --first-day --test-from --windows --out-tag --long-features --stack
│   ├── compare/run.py         # Create: Task 2 ของแผนนี้
│   └── longterm_study/run.py  # Create: Task 3 ของแผนนี้
├── data/<T>_1h.csv            # ดึงใน Task 3
├── tests/ test_compare.py test_longterm.py test_stacking.py
└── results/ 5m_same/ compare/
```

---

### Task 1: ชุด B — 5 นาทีเฉพาะวันที่ 1 นาทีมี

**ทำอะไร/ทำไม:** แยกผลของ "ขนาดแท่ง" ออกจาก "จำนวนวัน" · รัน 5m ด้วยข้อมูลช่วงเดียวกับ 1m, หน้าต่างเดียวกับ 1m, วัน test เดียวกับ 1m

**Files:** Modify `tasks/task{1,2,3}_*/run.py`, `intraday/dataset.py` (ถ้า `first_day` ยังไม่ตัดจริง) · Test `tests/test_compare.py`

**Interfaces:**
- Consumes: `build_dataset(ticker, interval, ..., first_day)`, `run_wfv(ds, task, family, window_grid=..., test_from=...)`
- Produces: run.py ตัวเลือกเพิ่ม `--first-day YYYY-MM-DD` (→ `build_dataset(first_day=)`), `--test-from YYYY-MM-DD` (→ `run_wfv(test_from=)`), `--windows 1,3,5,8,all` (→ `window_grid`, `all` = None), `--out-tag NAME` (เขียน `results/<NAME>/<taskN>/` แทน `results/<interval>/`, default = interval) · ไม่ส่งตัวเลือกพวกนี้ = พฤติกรรมเดิมทุกอย่าง

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_first_day_drops_earlier_days():
    ds = build_dataset("KBANK", interval="5m", first_day=FIRST_1M_DAY)
    assert ds.frame.date.min() >= FIRST_1M_DAY
def test_run_py_defaults_unchanged():
    a = task2_run.parse_args(["--family", "ml"])
    assert a.interval == "1m" and a.out_tag is None and a.windows is None and a.first_day is None
```

- [ ] **Step 2: รันให้ fail** — Run: `$PY -m pytest tests/test_compare.py -v` · Expected: FAIL (`parse_args` ไม่มี หรือไม่มีตัวเลือกใหม่)
- [ ] **Step 3: แยก `parse_args(argv)` ออกจาก `main` ใน run.py ทั้ง 3 ไฟล์ แล้วเพิ่มตัวเลือกตาม Interfaces**
- [ ] **Step 4: รันให้ผ่าน** (2 passed) แล้วรัน `$PY -m pytest -v` ทั้งชุดต้องผ่าน
- [ ] **Step 5: รันชุด B** — Run: `for t in task1_price task2_direction task3_evenodd; do $PY tasks/$t/run.py --family all --interval 5m --first-day 2026-09-28 --test-from 2026-10-08 --windows 1,3,5,8,all --out-tag 5m_same; done` · Expected: `results/5m_same/task2/ml_predictions.csv` วัน test แรก 2026-10-08 และจำนวนวัน test เท่ากับของ `results/1m/`
- [ ] **Step 6: Commit** — `git add tasks/ intraday/ tests/test_compare.py results/5m_same/ && git commit -m "feat(compare): 5m run restricted to 1m days (set B)"`

---

### Task 2: เทียบ A / B / C และเฉลี่ยผลทาย 1m+5m

**ทำอะไร/ทำไม:** ตอบคำถาม 1-2 บนแถวที่จับคู่กันแล้ว · AVG ไม่ต้องเทรนเพิ่ม ไม่มีความเสี่ยงรั่ว ถ้า AVG ไม่ดีขึ้น stacking ก็ไม่น่าช่วย

**Files:** Create `intraday/compare.py`, `tasks/compare/run.py` · Modify `intraday/report.py` (`write_compare_report`) · Test `tests/test_compare.py`

**Interfaces:**
- Consumes: `results/1m/taskN/<family>_predictions.csv` (A), `results/5m_same/...` (B), `results/5m/...` (C) · `summarize`-style metric จาก `intraday/metrics.py`
- Produces:
  - `load_selected(path: Path, test_from: date = COMPARE_TEST_FROM) -> pd.DataFrame` — แถว `split=="test" & selected` ที่ `fold_test_day >= test_from`
  - `align_decisions(preds: dict[str, pd.DataFrame]) -> pd.DataFrame` — long format คอลัมน์ `setup` + คอลัมน์เดิม · เก็บเฉพาะ `(ticker, fold_test_day, decision_minute)` ที่มีครบทุก setup
  - `average_predictions(aligned: pd.DataFrame, a: str = "A", b: str = "C", name: str = "AVG") -> pd.DataFrame` — เพิ่มแถว setup `name` ที่ `y_pred = (y_pred_a + y_pred_b) / 2` (price = เฉลี่ยผลตอบแทน, อื่น ๆ = เฉลี่ยความน่าจะเป็น) · `y_true`, `close`, `y_price` จาก a
  - `interval_study(aligned: pd.DataFrame, task: str) -> pd.DataFrame` ต่อ (ticker, family, setup): metric หลัก (price: `mae`, `mae_gain` · อื่น ๆ: `acc`, `bal_acc`, `baseline_acc`, `p_value` บนแถวที่ไม่ซ้อนกัน `(decision_minute − 4) % 15 == 0` ซึ่งเป็นแถวชุดเดียวกันทุก setup) + `days_better_than_A` + `sign_p` (sign test รายวันเทียบ A)
  - CLI `python tasks/compare/run.py --family ml|cnn|all` → `results/compare/interval_study.md` (+ csv) · `write_compare_report()` → `results/compare/REPORT.md` หัวข้อ "1m vs 5m" (A vs B, B vs C แยกย่อหน้า, แถว AVG, ข้อจำกัดวัน test)

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_align_keeps_only_common_decisions():
    a = _preds(decision_minute=range(0, 30)); c = _preds(decision_minute=range(4, 30, 5))
    out = align_decisions({"A": a, "C": c})
    assert sorted(out.decision_minute.unique()) == [4, 9, 14, 19, 24, 29]
    assert out.groupby("setup").size().nunique() == 1
def test_average_predictions_is_mean_of_two():
    al = align_decisions({"A": _preds(decision_minute=[4], y_pred=[0.8]), "C": _preds(decision_minute=[4], y_pred=[0.4])})
    avg = average_predictions(al)
    assert avg[avg.setup == "AVG"].y_pred.iloc[0] == pytest.approx(0.6)
def test_load_selected_filters_test_days(tmp_path):
    p = tmp_path / "x.csv"; _preds_csv(p, days=["2026-10-07", "2026-10-08"])
    assert set(load_selected(p).fold_test_day.astype(str)) == {"2026-10-08"}
```

(`_preds`, `_preds_csv` = helper ใน `tests/conftest.py` สร้างแถวตามคอลัมน์ของ `run_wfv` โดย `split="test"`, `selected=True`)

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน `compare.py`, `tasks/compare/run.py`, `write_compare_report`** · **Step 4: รันให้ผ่าน** (test ใน `test_compare.py` ทั้งหมด 5 passed)
- [ ] **Step 5: รันจริง** — Run: `$PY tasks/compare/run.py --family all` · Expected: `results/compare/interval_study.md` มีแถว A/B/C/AVG ทั้ง 3 task × 2 หุ้น × 2 family · จำนวนแถวต่อ setup เท่ากัน
- [ ] **Step 6: อ่านผลแบบซื่อตรง** ใน `results/compare/REPORT.md` · ถ้าไม่มีชุดไหนชนะ baseline (p ≥ 0.05 ทุกแถว) ให้หยุด รายงานผู้ใช้ และถามก่อนทำ Task 3-4
- [ ] **Step 7: Commit** — `git add intraday/ tasks/compare/ tests/ results/compare/ && git commit -m "feat(compare): 1m vs 5m interval study and averaged predictions"`

---

### Task 3: ฐานระยะยาวแบบ feature + ทดสอบ "ศุกร์เทขาย"

**ทำอะไร/ทำไม:** แพทเทิร์นรายสัปดาห์ต้องใช้หลายสิบสัปดาห์ → แท่ง 1h ตั้งแต่ 2024 · (1) ตอบตรง ๆ ว่าศุกร์เทขายจริงไหม (2) ใส่สถิติระยะยาวเป็น feature ให้โมเดล 1m และ 5m แล้วเทียบกับไม่ใส่

**Files:** Create `intraday/longterm.py`, `tasks/longterm_study/run.py` · Modify `intraday/dataset.py` (`build_dataset(..., long_features: bool = False)`), `intraday/cnn/model.py` (`SmallCNN(in_hw, n_extra=0)`: ต่อเวกเตอร์หลัง Flatten ก่อน Linear), `intraday/cnn/learner.py` (รับ extra features คู่กับภาพ), run.py (`--long-features`), `intraday/report.py` · Data `data/<T>_1h.csv` · Test `tests/test_longterm.py`

**Interfaces:**
- Consumes: `scripts/fetch_intraday.py --intervals 1h`, `load_bars(ticker, interval="1h")`
- Produces:
  - `session_returns(bars_1h: pd.DataFrame) -> pd.DataFrame` index `(date, segment)`: `ret` (close แท่งสุดท้ายของช่วง / open แท่งแรกของช่วง − 1), `dow` (0=จันทร์ … 4=ศุกร์), `day_close`
  - `LONG_FEATURE_NAMES = ("dow_seg_mean", "dow_seg_t", "seg_mean_20d", "ret_5d", "ret_20d", "is_friday")`
  - `long_features(sess: pd.DataFrame, lookback_weeks: int = LONG_LOOKBACK_WEEKS) -> pd.DataFrame` index `(date, segment)`: `dow_seg_mean`/`dow_seg_t` = ค่าเฉลี่ย/ค่า t ของ `ret` ช่วงเดียวกัน วันในสัปดาห์เดียวกัน 52 ครั้งล่าสุด **ก่อน** วันนั้น · `seg_mean_20d` = ค่าเฉลี่ย `ret` ช่วงเดียวกัน 20 วันทำการก่อนหน้า · `ret_5d`/`ret_20d` = ผลตอบแทน `day_close` 5/20 วันถึงวันก่อนหน้า · `is_friday`
  - `friday_study(sess: pd.DataFrame) -> pd.DataFrame` ต่อ (segment, year ∈ "2024"/"2025"/"2026"/"all"): `mean_fri`, `mean_mon_thu`, `n_fri`, `n_other`, `p_welch` (`ttest_ind(equal_var=False)`)
  - `build_dataset(..., long_features=True)` join `(date, segment)` → `ds.frame` มี `LONG_FEATURE_NAMES` · run.py `--long-features` → `extra_cols=LONG_FEATURE_NAMES`, out-tag ต่อท้าย `_long` (เช่น `results/1m_long/`)

- [ ] **Step 1: ดึงข้อมูล 1h** — Run: `$PY scripts/fetch_intraday.py --intervals 1h` · Expected: `data/KBANK_1h.csv`, `data/ADVANC_1h.csv` เริ่มราว 2024-01-02 (ถ้า token แบบไม่ล็อกอินได้น้อยกว่านี้ ให้จดวันเริ่มจริงใน `data/README.md`) · commit `data: 1-hour bars since 2024`
- [ ] **Step 2: เขียน test ที่ fail**

```python
def test_long_features_are_causal(sess_synthetic):            # fixture: 2 ปี, ret สุ่ม
    a = long_features(sess_synthetic); d = sess_synthetic.index.get_level_values(0)[300]
    s2 = sess_synthetic.copy(); s2.loc[s2.index.get_level_values(0) >= d, "ret"] += 0.05
    pd.testing.assert_frame_equal(a.loc[:d], long_features(s2).loc[:d])   # รวมวัน d เอง: ต้องไม่เห็น ret ของวันนั้น
def test_dow_seg_mean_matches_manual(sess_synthetic):
    f = long_features(sess_synthetic); key = f.index[-1]; s = sess_synthetic
    past = s[(s.index.get_level_values(0) < key[0]) & (s.index.get_level_values(1) == key[1]) & (s.dow == s.loc[key, "dow"])].tail(52)
    assert f.loc[key, "dow_seg_mean"] == pytest.approx(past.ret.mean())
def test_friday_study_detects_planted_drop(sess_with_friday_drop):   # ศุกร์บ่าย −0.3% ทุกสัปดาห์
    row = friday_study(sess_with_friday_drop).query("segment == 'afternoon' and year == 'all'").iloc[0]
    assert row.mean_fri < row.mean_mon_thu and row.p_welch < 0.01
def test_small_cnn_accepts_extra_features():
    m = SmallCNN((64, 64), n_extra=6); assert m(torch.zeros(2, 1, 64, 64), torch.zeros(2, 6)).shape == (2, 1)
```

- [ ] **Step 3: รันให้ fail** · **Step 4: เขียนตาม Interfaces** · **Step 5: รันให้ผ่าน** (4 passed) + `$PY -m pytest -v` ทั้งชุดผ่าน
- [ ] **Step 6: รัน friday study** — Run: `$PY tasks/longterm_study/run.py` → `results/compare/friday_study.md` + `results/compare/dow_profile.png` (ผลตอบแทนเฉลี่ยตามวันในสัปดาห์ × ช่วง ต่อหุ้น) · เขียนผลตามจริง (p ≥ 0.05 = ไม่พบหลักฐานว่าศุกร์เทขาย)
- [ ] **Step 7: รันโมเดลแบบมีฐาน** — Run: `for t in task1_price task2_direction task3_evenodd; do $PY tasks/$t/run.py --family all --long-features; $PY tasks/$t/run.py --family all --interval 5m --long-features; done` · เพิ่ม setup `A_long`, `C_long` ใน `tasks/compare/run.py` แล้วรันใหม่ · REPORT หัวข้อ "ฐานระยะยาว": มี vs ไม่มี บนแถว test เดียวกัน
- [ ] **Step 8: Commit** — `git add intraday/ tasks/ tests/ results/ && git commit -m "feat(compare): long-term base features and Friday study"`

---

### Task 4: Stacking — โมเดล 5 นาทีระยะยาวเป็น feature ของโมเดล 1 นาที

**ทำอะไร/ทำไม:** อีกแบบของ "เอาระยะยาวเป็นฐาน" ตามที่ผู้ใช้เสนอ: walk-forward โมเดลยาวก่อน แล้วเอาผลทายเป็น feature ของโมเดลสั้น

**Files:** Create `intraday/stacking.py` · Modify `intraday/dataset.py` (`build_dataset(..., stack: bool = False)`), run.py (`--stack`), `tasks/compare/run.py` (setup `A_stack`, `L`) · Test `tests/test_stacking.py`

**Interfaces:**
- Consumes: `run_wfv`, `build_dataset(ticker, "5m")`, `make_folds`
- Produces:
  - `long_model_predictions(ticker: str, task: str, family: str = "ml", model: str = "hgb", window: int = STACK_WINDOW, test_from: date = FIRST_1M_DAY) -> pd.DataFrame` — `run_wfv` บน 5m ทุกวันด้วย `models=(<baseline>, model)`, `window_grid=(window,)`, `test_from` แล้วเก็บแถว `split=="test"` ของ `model` (ไม่ใช้ `selected` เพื่อให้ L เป็นตัวเดียวกันทุกวัน) · cache ที่ `results/compare/long_preds_<ticker>_<task>_<family>.csv`
  - `asof_join(frame_1m: pd.DataFrame, long_preds: pd.DataFrame, name: str) -> pd.Series` — ต่อแถว 1m ใช้ผลทาย L ล่าสุดของวันเดียวกันที่ `decision_minute ≤` ของแถวนั้น · ก่อนแท่ง 5m แรกของวัน → ค่ากลาง (direction/evenodd 0.5, price 0.0)
  - `build_dataset(..., stack=True)` เพิ่มคอลัมน์ `p_long` (direction, evenodd) หรือ `ret_long` (price) · run.py `--stack` → `extra_cols=("p_long",)` หรือ `("ret_long",)`, out-tag `1m_stack`

- [ ] **Step 1: เขียน test ที่ fail**

```python
def test_long_predictions_are_out_of_sample(long_preds_and_folds):   # fixture: synthetic 5m 40 วัน, window=5
    preds, folds = long_preds_and_folds
    for f in folds:
        assert all(d < f.test_day for d in f.refit_days)
        assert (preds[preds.fold_test_day == f.test_day].datetime.dt.date == f.test_day).all()
    assert preds.fold_test_day.min() == folds[0].test_day
def test_asof_join_never_looks_ahead():
    lp = _long_preds(day="2026-10-01", decision_minute=[4, 9, 14], y_pred=[0.1, 0.2, 0.3])
    fr = _frame_1m(day="2026-10-01", decision_minute=[3, 4, 8, 9, 13])
    assert list(asof_join(fr, lp, "p_long")) == [0.5, 0.1, 0.1, 0.2, 0.2]
def test_asof_join_does_not_carry_across_days():
    lp = _long_preds(day="2026-10-01", decision_minute=[294], y_pred=[0.9])
    fr = _frame_1m(day="2026-10-02", decision_minute=[0])
    assert list(asof_join(fr, lp, "p_long")) == [0.5]
```

- [ ] **Step 2: รันให้ fail** · **Step 3: เขียน** · **Step 4: รันให้ผ่าน** (3 passed) + `$PY -m pytest -v` ทั้งชุดผ่าน
- [ ] **Step 5: รันจริง** — Run: `for t in task1_price task2_direction task3_evenodd; do $PY tasks/$t/run.py --family all --stack; done && $PY tasks/compare/run.py --family all`
- [ ] **Step 6: REPORT หัวข้อ "Stacking"** — ตารางเดียวบนแถว test เดียวกัน: A (1m เปล่า) · A_long · A_stack · L (5m W=20 อย่างเดียว) · AVG · baseline · เขียนผลตามจริง
- [ ] **Step 7: Commit + push** — `git add intraday/ tasks/ tests/ results/ && git commit -m "feat(compare): stack long 5m model into 1m model" && git push origin final`

---

## ลำดับและสิ่งที่ได้

| Task | คำถามที่ตอบ |
|---|---|
| 1-2 | 1m หรือ 5m ดีกว่า, เพราะขนาดแท่งหรือจำนวนวัน, เฉลี่ยสองตัวช่วยไหม · **จุดตัดสินใจ:** ไม่มีตัวไหนชนะ baseline → ถามผู้ใช้ก่อนไปต่อ |
| 3 | ศุกร์เทขายจริงไหม, ฐานระยะยาวแบบ feature ช่วยไหม |
| 4 | stacking ช่วยไหม เทียบกับ feature และ AVG |
