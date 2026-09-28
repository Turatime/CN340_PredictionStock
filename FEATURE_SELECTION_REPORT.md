# รายงานการคัดเลือกตัวแปร (Feature Selection Report)
**โครงการ:** CN340 Machine Learning Stock Trading Project  
**ปรับปรุงล่าสุด:** 27 กันยายน 2026  
**Git Branch:** `feature-pruning`  
**สคริปต์ที่ใช้จริง:** [`feature_selection/select_features.py`](feature_selection/select_features.py)  
**ผลลัพธ์ดิบ:** [`feature_selection/results/`](feature_selection/results/)

---

## 📌 1. สรุป

* เริ่มจาก Candidate Features 13–32 ตัวต่อ Task แล้วคัดเหลือ **2–12 ตัว** จำนวนที่ได้แตกต่างกันตาม Task และหุ้น เพราะใช้จุดที่ Validation Loss ต่ำที่สุดจริง ไม่มีการกำหนดจำนวนตายตัว
* การคัดเลือกทั้งหมดใช้เฉพาะ **Train Window ของ Fold 1 (2021-01-01 ถึง 2023-12-31, ตัด Embargo 5 วันท้าย)** ไม่มีการอ่านข้อมูล Test ปี 2024–2026
* รันซ้ำได้ด้วยคำสั่งเดียว และมีคำสั่งตรวจว่ารายการฟีเจอร์ในโค้ดตรงกับผลคัดเลือก:

```bash
python3 feature_selection/select_features.py              # คัดเลือกและบันทึกผล (~45 วินาที)
python3 feature_selection/select_features.py --check      # ตรวจว่า get_feature_columns() ตรงกับผลล่าสุด
python3 feature_selection/select_features.py --stability  # รันซ้ำบน Train ของทั้ง 3 Folds เพื่อดูความเสถียร
```

> **หมายเหตุประวัติ:** เวอร์ชันก่อนหน้าบน Branch นี้ใช้กฎ 1-SE ร่วมกับ `min_features=4` ซึ่งทำให้ทุก Task ถูกบังคับให้เหลือ 4 ตัวพอดี (เพราะ 1-SE เลือกชุดที่เล็กที่สุดเสมอ จึงไปหยุดที่ขั้นต่ำ) และสคริปต์ที่ใช้ถูกลบออกจาก Repo ไปแล้ว เวอร์ชันนี้แทนที่ด้วยสคริปต์ที่เก็บไว้ใน Repo และเลือกจุด Min Loss โดยไม่ล็อกขั้นต่ำ

---

## 🔬 2. ระเบียบวิธี (Methodology)

```
[Candidate Features: 13–32 ตัว ต่อ Task/หุ้น]  (ค่าคงที่ *_CANDIDATE_FEATURES ใน task*/features/task_features.py)
         │
         ▼
[Phase A: ตัดฟีเจอร์ซ้ำซ้อน |r| >= 0.88 บน Fold 1 Train]
         │  (เหลือ 12–26 ตัว)
         ▼
[Phase B: Backward Elimination บน 3 Inner Expanding Splits]
  - Proxy Model: Ridge (Regression, วัด Return MAE) / L2-LogisticRegression C=0.1 (Classification, วัด Log-Loss)
  - ตัดทีละตัวที่ทำให้ Loss เฉลี่ยดีที่สุด จนเหลือ 1 ตัว
  - ห้ามตัด Overnight_Gap / Adj_Overnight_Gap (Morning Gap Anchor)
         │
         ▼
[เลือกจุด k ที่ Mean Validation Loss ต่ำที่สุด → 2–12 ตัว]
```

### Phase A: กฎเลือกตัวที่ตัดเมื่อเจอคู่ซ้ำซ้อน
| คู่ที่ซ้ำซ้อน | ตัดออก | เหตุผล |
| :--- | :--- | :--- |
| `Overnight_Gap` / `Adj_Overnight_Gap` vs `Intraday_Return` | `Intraday_Return` | ใน Same-Day มีค่า $\|r\| \approx 1$ เพราะ `Price_1600 = Close.shift(1)` |
| `Dist_EMA5/10/20` vs `Price_vs_SMA5/20` | `Dist_EMA*` | วัดระยะห่างจากเส้นค่าเฉลี่ยแบบเดียวกัน |
| `Garman_Klass_Vol` vs `Parkinson_Vol` | `Parkinson_Vol` | Volatility Estimator ซ้อนกัน |
| `Price_Fractional` vs `Tick_Spread` | `Tick_Spread` | มีกฎไว้ แต่ไม่ถูกใช้จริงเพราะด้วย Tick 1.00 (KBANK) / 0.50 (ADVANC) สองตัวนี้มี $\|r\| < 0.88$ |
| `ROC_1D` vs `VWAP_Slope` | `VWAP_Slope` | |
| `Norm_Intraday_Range` vs `Market_Urgency` | `Market_Urgency` | |
| คู่อื่นที่ไม่มีกฎ | ตัวที่มีสหสัมพันธ์เฉลี่ยกับฟีเจอร์อื่นสูงกว่า | |

### Phase B: Inner Splits (ภายใน Fold 1 Train)
* Split 1: Train 55% แรก (ตัด Embargo 5 วัน) → Validate 55–70%
* Split 2: Train 70% แรก (ตัด Embargo 5 วัน) → Validate 70–85%
* Split 3: Train 85% แรก (ตัด Embargo 5 วัน) → Validate 85–100%

---

## 📋 3. ผลการคัดเลือก

| Task | หุ้น | Candidate | หลัง Phase A | **เลือกได้** | Loss (หลัง Phase A → ที่เลือก) | ฟีเจอร์ที่เลือก |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Same-Day Price (T1) | ADVANC | 20 | 15 | **2** | MAE 0.0071 → 0.0069 | `Volat_20D`, `Overnight_Gap` |
| Same-Day Price (T1) | KBANK | 20 | 12 | **2** | MAE 0.0077 → 0.0076 | `Volat_20D`, `Overnight_Gap` |
| Same-Day Direction (T2) | ADVANC | 15 | 12 | **7** | LL 0.6192 → 0.6137 | `RSI_14`, `MACD_Hist`, `Price_Velocity`, `Upper_Shadow`, `Overnight_Gap`, `ROC_1D`, `Lag1_Return` |
| Same-Day Direction (T2) | KBANK | 16 | 14 | **5** | LL 0.6270 → 0.6230 | `RSI_14`, `MACD_Hist`, `Overnight_Gap`, `Norm_Intraday_Range`, `Garman_Klass_Vol` |
| Same-Day Even/Odd (T3) | ADVANC | 14 | 13 | **5** | LL 0.7002 → 0.6842 | `Upper_Shadow`, `Adj_Overnight_Gap`, `Price_Velocity`, `BB_Bandwidth`, `Is_Dividend_Season` |
| Same-Day Even/Odd (T3) | KBANK | 13 | 12 | **4** | LL 0.7012 → 0.6865 | `Spread_VWAP`, `Vol_Ratio_5D`, `Adj_Overnight_Gap`, `Reversal_Pressure` |
| Next-Day Price (T1) | ADVANC | 32 | 25 | **7** | MAE 0.0079 → 0.0074 | `Overnight_Gap`, `Lag1_Return`, `Upper_Shadow`, `MACD_Hist`, `Vol_Ratio_5D`, `Is_Dividend_Season`, `Is_Month_End` |
| Next-Day Price (T1) | KBANK | 32 | 26 | **2** | MAE 0.0095 → 0.0089 | `Overnight_Gap`, `Price_Velocity` |
| Next-Day Direction (T2) | ADVANC | 32 | 25 | **12** | LL 0.6958 → 0.6674 | `Overnight_Gap`, `Lag1_Return`, `Lag3_Return`, `Price_Velocity`, `BB_Bandwidth`, `Volat_5D`, `Volat_20D`, `RSI_14`, `MACD_Hist`, `Vol_Ratio_5D`, `Is_Friday`, `Is_Month_End` |
| Next-Day Direction (T2) | KBANK | 32 | 26 | **7** | LL 0.7134 → 0.6906 | `ROC_5D`, `Overnight_Gap`, `Lag2_Return`, `BB_PercentB`, `Upper_Shadow`, `RSI_14`, `MACD_Hist` |
| Next-Day Even/Odd (T3) | ADVANC | 21 | 19 | **5** | LL 0.7043 → 0.6841 | `Lag1_EvenOdd`, `Lag2_EvenOdd`, `Lag3_EvenOdd`, `Rolling_Even_Ratio_5D`, `Lower_Shadow` |
| Next-Day Even/Odd (T3) | KBANK | 21 | 21 | **7** | LL 0.7308 → 0.6873 | `Price_Fractional`, `Tick_Spread`, `Lower_Shadow`, `Vol_Ratio_5D`, `Day_of_Week`, `Is_Friday`, `Is_Month_End` |

(MAE = Return MAE บน Inner Validation, LL = Log-Loss; Trajectory ทีละขั้นอยู่ที่ `feature_selection/results/trajectory_<task>_<ticker>.csv`)

### ตัวอย่าง Trajectory: Task 2 Next-Day ADVANC
| k | ตัวที่ตัดในขั้นนี้ | Mean Log-Loss | SE |
| :---: | :--- | :---: | :---: |
| 25 | (หลัง Phase A) | 0.6958 | ±0.0105 |
| 20 | `Vol_Regime_Ratio` | 0.6795 | ±0.0097 |
| 15 | `ROC_5D` | 0.6679 | ±0.0095 |
| **12** | `EMA_Cross_5_20` | **0.6674** | ±0.0100 | 
| 8 | `Price_Velocity` | 0.6682 | ±0.0057 |
| 4 | `BB_Bandwidth` | 0.6708 | ±0.0044 |
| 1 | `Lag1_Return` | 0.6844 | ±0.0025 |

> ⚠️ **ข้อควรระวังที่ควรบอกกรรมการตรงๆ:** ช่วง k≈4–15 มี Loss ต่างกันน้อยกว่า 1 SE หมายความว่าความต่างระหว่าง 4, 8 หรือ 12 ฟีเจอร์ **ไม่มีนัยสำคัญทางสถิติ** บน Inner Validation ชุดนี้ การเลือกจุด Min Loss คือการเลือกค่าที่ดีที่สุดตามตัวเลข ไม่ได้แปลว่า 12 ตัวดีกว่า 4 ตัวอย่างชัดเจน (ถ้าใช้กฎ 1-SE โดยไม่ล็อกขั้นต่ำ จะได้เพียง 1–3 ตัว)

---

## 🔄 4. ความเสถียรข้าม Fold (Cross-Fold Stability)

รันการคัดเลือกเดียวกันแยกอิสระบน Train ของแต่ละ Fold (2021–23, 2022–24, 2023–25) แล้วนับว่าฟีเจอร์ที่ใช้จริง (จาก Fold 1) ถูกเลือกซ้ำกี่ Fold (`feature_selection/results/cross_fold_stability.csv`):

| Task | หุ้น | k ต่อ Fold | ฟีเจอร์ที่ถูกเลือกซ้ำ ≥ 2/3 Folds |
| :--- | :--- | :---: | :--- |
| Same-Day T1 | ADVANC | 2 / 3 / 6 | — (มีแค่ `Overnight_Gap`) |
| Same-Day T1 | KBANK | 2 / 3 / 7 | — (มีแค่ `Overnight_Gap`) |
| Same-Day T2 | ADVANC | 7 / 6 / 4 | `ROC_1D` 3/3, `Lag1_Return` 3/3, `MACD_Hist` 2/3, `Price_Velocity` 2/3 |
| Same-Day T2 | KBANK | 5 / 7 / 10 | `RSI_14` 3/3, `MACD_Hist` 3/3, `Garman_Klass_Vol` 3/3 |
| Same-Day T3 | ADVANC | 5 / 7 / 2 | `Upper_Shadow`, `Price_Velocity`, `Is_Dividend_Season` 2/3 |
| Same-Day T3 | KBANK | 4 / 3 / 1 | `Reversal_Pressure` 2/3 |
| Next-Day T1 | ADVANC | 7 / 1 / 7 | `Upper_Shadow` 2/3 |
| Next-Day T1 | KBANK | 2 / 1 / 6 | — |
| Next-Day T2 | ADVANC | 12 / 6 / 5 | `Lag1_Return`, `Price_Velocity`, `MACD_Hist` 2/3 |
| Next-Day T2 | KBANK | 7 / 10 / 11 | `MACD_Hist` 3/3, `Lag2_Return`, `Upper_Shadow` 2/3 |
| Next-Day T3 | ADVANC | 5 / 7 / 5 | `Rolling_Even_Ratio_5D` 3/3, `Lag2_EvenOdd` 2/3, `Lag3_EvenOdd` 2/3 |
| Next-Day T3 | KBANK | 7 / 4 / 3 | `Lower_Shadow` 2/3 |

**การตีความ:**
* `Overnight_Gap` / `Adj_Overnight_Gap` ถูกห้ามตัดใน Phase B จึงอยู่ครบ 3/3 เสมอ **ไม่ใช่หลักฐานความเสถียร**
* ใน Same-Day Direction (T2) ฟีเจอร์โมเมนตัม/Oscillator ถูกเลือกซ้ำค่อนข้างสม่ำเสมอ
* ใน Next-Day Price (T1) และ Even/Odd (T3) ชุดที่เลือกเปลี่ยนไปมากระหว่าง Fold ซึ่งสอดคล้องกับการที่ Task เหล่านี้แทบไม่มีสัญญาณ (ดูหัวข้อ 5)

---

## 📊 5. เปรียบเทียบผล Out-of-Sample (649–650 วันเทรด, 2024–2026)

ตัวเลขทั้งหมดคำนวณจาก `task*/backtest/error_analysis_*.csv` ของแต่ละเวอร์ชัน (Pooled ทั้ง 3 Folds):

| Task | หุ้น | ตัวชี้วัด | ฟีเจอร์เต็ม (13–32) | ล็อก 4 ตัว | Min Loss (ก่อนจูน) | **Min Loss + จูน (ปัจจุบัน)** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Same-Day Price (T1) | ADVANC | Return MAE / R² vs 0 / Dir Acc | 0.877% / 0.206 / 62.3% | 0.853% / 0.208 / 59.4% | 0.860% / 0.203 / 62.5% | **0.849% / 0.214 / 57.5%** |
| Same-Day Price (T1) | KBANK | Return MAE / R² vs 0 / Dir Acc | 0.730% / 0.342 / 65.8% | 0.719% / 0.344 / 69.5% | 0.717% / 0.346 / 70.9% | **0.717% / 0.339 / 71.1%** |
| Next-Day Price (T1) | ADVANC | Return MAE / R² vs 0 | 0.977% / -0.013 | 0.984% / -0.023 | 0.978% / -0.018 | **0.953% / +0.000** |
| Next-Day Price (T1) | KBANK | Return MAE / R² vs 0 | 0.872% / -0.007 | 0.866% / -0.014 | 0.854% / +0.003 | **0.870% / -0.024** |
| Same-Day Direction (T2) | ADVANC | Acc / Bal Acc / F1 | 67.5% / 64.1% / 53.6% | 65.7% / 62.5% / 52.0% | 66.3% / 63.4% / 53.7% | **68.2% / 65.2% / 55.9%** |
| Same-Day Direction (T2) | KBANK | Acc / Bal Acc / F1 | 65.2% / 63.8% / 57.0% | 69.4% / 67.5% / 60.6% | 69.1% / 66.8% / 58.9% | **71.1% / 68.0% / 58.8%** |
| Next-Day Direction (T2) | ADVANC | Acc / Bal Acc / F1 / AUC | 58.4% / 50.4% / 15.1% / 0.522 | 56.9% / 48.4% / 8.5% / 0.519 | 56.9% / 49.8% / 20.4% / 0.483 | **58.1% / 50.6% / 19.5% / 0.514** |
| Next-Day Direction (T2) | KBANK | Acc / Bal Acc / F1 / AUC | 56.5% / 51.2% / 26.9% / 0.481 | 56.9% / 50.2% / 16.7% / 0.513 | 58.9% / 53.1% / 27.6% / 0.524 | **58.1% / 51.6% / 20.9% / 0.526** |
| Same-Day Even/Odd (T3) | ADVANC | Acc / Bal Acc | 51.4% / 49.2% | 54.6% / 51.6% | 54.3% / 51.7% | **50.5% / 48.4%** |
| Same-Day Even/Odd (T3) | KBANK | Acc / Bal Acc | 48.0% / 48.9% | 45.5% / 45.3% | 45.5% / 45.3% | **44.6% / 44.9%** |
| Next-Day Even/Odd (T3) | ADVANC | Acc / Bal Acc | 52.1% / 50.7% | 54.7% / 52.3% | 54.2% / 52.3% | **53.0% / 50.3%** |
| Next-Day Even/Odd (T3) | KBANK | Acc / Bal Acc | 50.1% / 51.1% | 47.5% / 47.4% | 48.8% / 48.8% | **48.8% / 49.1%** |

(Same-Day T3 KBANK ได้ชุดฟีเจอร์เดียวกับเวอร์ชัน 4 ตัว คอลัมน์นั้นจึงเท่ากันก่อนจูน)

### การจูน Hyperparameter ([`model_tuning.py`](model_tuning.py))
* จูนบน Inner Validation เดิมของแต่ละ Fold (80% แรกของ Train Window เป็น Inner Train, 20% หลังเป็น Inner Val, เว้น Embargo 5 วัน) ด้วยเกณฑ์เดียวกับที่ใช้เลือกโมเดล (Accuracy สำหรับ Classification, Price RMSE สำหรับ Regression) แล้วค่อย Retrain บน Train Window เต็มด้วยค่าที่ได้ **ไม่แตะข้อมูล Test**
* Search Space ของโมเดล Tree มีแต่ตัวเลือกที่ถูกจำกัดความซับซ้อน (RandomForest ลึก 3–5 และ ≥ 20 ตัวอย่างต่อ Leaf; CatBoost/XGBoost ลึก 2–3 พร้อม L2) เพื่อลด Overfitting โมเดลเชิงเส้น/Kernel/ANN จูนค่า Regularization (C, alpha)
* ค่าที่ได้ของโมเดล Fold 3 ถูกบันทึกใน `hyperparameters` ของไฟล์โมเดลใน `models/`
* **ผล:** Same-Day Direction ดีขึ้นชัดเจน (ADVANC 66.3% → 68.2%, KBANK 69.1% → 71.1%) ส่วน Task อื่นเปลี่ยนในระดับ Noise บางตัวดีขึ้น บางตัวแย่ลง (เช่น Same-Day Price ADVANC Dir Acc 62.5% → 57.5% แม้ MAE ดีขึ้น เพราะ Ridge alpha=100 ถูกเลือกจาก RMSE) — ไม่ได้เลือกเวอร์ชันตามผล Test

---

## 🛡️ 6. ผลการตรวจ Data Leakage, Overfitting และต้นทุนการเทรด

| หัวข้อ | วิธีตรวจ | ผล |
| :--- | :--- | :--- |
| Lookahead ในฟีเจอร์ | คำนวณฟีเจอร์จากข้อมูลที่ตัดที่ 400/700/1,000/1,250 แถว เทียบกับข้อมูลเต็ม (ทั้ง 6 Tasks × 2 หุ้น) | ✅ ต่างกัน 0.0 ทุกค่า |
| Same-Row Leakage (Same-Day) | เปลี่ยน Close/High/Low/Volume ของวันที่ทำนาย แล้วดูว่าฟีเจอร์วันนั้นเปลี่ยนไหม | ✅ ไม่เปลี่ยน (ใช้แค่ Open ของวันนั้น = Strategy Leakage ที่ระบุไว้แล้ว) |
| Normalization | `StandardScaler` fit เฉพาะ Train ของแต่ละ Fold, ใช้เฉพาะ ANN/SVM/LogReg/Ridge; paper trader ใช้ชุดโมเดลเดียวกัน | ✅ ถูกต้อง |
| Feature Selection | ใช้เฉพาะ Fold 1 Train (≤ 2023-12-31 ตัด Embargo 5 วัน) | ✅ ไม่แตะ Test |
| Overfitting | เทียบ Train vs Test ของโมเดล Fold 3 ที่ใช้จริง | 🟡 ก่อนจูน Tree มีช่องว่างใหญ่ (Next-Day Direction KBANK CatBoost 81.7% → 53.0%) หลังจำกัดความซับซ้อน + จูน ช่องว่างสูงสุดลดจาก 28.7 เหลือ 16.4 จุด; Next-Day Direction เหลือ 7.5–11.0 จุด; ที่ยังสูงคือ Same-Day Even/Odd ADVANC (SVM 63.6% → 47.3%) และ Next-Day Price ADVANC (RF Dir Acc 53.8% → 37.8%) ซึ่งเป็น Task ที่ไม่มีสัญญาณอยู่แล้ว |
| Break-Even / Slippage | Slippage 1 Tick ตามตาราง SET รายวัน (0.25–0.50%/วัน) + ค่าคอม 0.336%, จำลองแบบ Long-Only ตามบัญชีเงินสด SET | ✅ ต้นทุนเฉลี่ย 0.68% (ADVANC) / 0.70% (KBANK) ต่อรอบ; Next-Day ขาดทุนเฉลี่ย -0.4% ถึง -0.6% ต่อเทรด (มีจุดกำไรเดียวคือ Next-Day Price ADVANC ที่ Hurdle ≥ 0.5% ซึ่งมีแค่ 4 เทรด ไม่มีนัยสำคัญ) |

> **หมายเหตุเรื่อง Tick Size ของฟีเจอร์:** ฟีเจอร์ `Tick_Spread` ใช้ Tick คงที่ (ADVANC 0.50 / KBANK 1.00) ให้ตรงกับ `task*/run.py` และ paper trader (แก้ให้ใช้ค่าเดียวกันแล้ว) เวอร์ชันก่อนหน้าของสคริปต์คัดเลือกใช้ค่าสลับกัน ทำให้ชุดฟีเจอร์ Next-Day Even/Odd เปลี่ยนไปเมื่อแก้ ซึ่งยืนยันว่า Task นี้ไม่มีสัญญาณจริง ชุดฟีเจอร์จึงอ่อนไหวต่อการเปลี่ยนแปลงเล็กน้อย

---

## 💡 7. ข้อสรุปที่ตรงไปตรงมา

1. **การคัดฟีเจอร์และการจูนไม่ได้ทำให้ผลดีขึ้นทุก Task:** Same-Day Direction ดีขึ้นกว่าชุดเต็ม (ADVANC 68.2% vs 67.5%, KBANK 71.1% vs 65.2%) แต่ Same-Day Even/Odd KBANK แย่ลง (44.6% vs 48.0%) และ Same-Day Price ADVANC Dir Acc ลดลง (57.5% vs 62.3%)
2. **การล็อก 4 ตัวทำให้ Next-Day Direction แย่ลง:** F1 ตกเหลือ 8.5% (ADVANC) และ 16.7% (KBANK) เพราะโมเดลแทบไม่ทาย Up การใช้จุด Min Loss + จูน ได้ 19.5% / 20.9%
3. **Next-Day ยังไม่มี Edge เหนือตลาด ไม่ว่าจะเลือกฟีเจอร์หรือจูนแบบไหน:** Balanced Accuracy 49.1–51.7%, AUC 0.48–0.53, Return R² ≈ 0 สอดคล้องกับ Weak-form EMH ระบบ Paper Trading จึงยังต้องใช้ Hurdle Gate ≥ 0.80% เพื่อ HOLD เงินสด
4. **ไม่มี Data Leakage จากการคัดเลือก:** ใช้แค่ Fold 1 Train (≤ 2023-12-31 ตัด Embargo) แต่ข้อจำกัดคือฟีเจอร์ชุดเดียวกันถูกใช้กับ Fold 2 และ 3 ด้วย (Fold 2/3 Train ซ้อนกับช่วงที่ใช้คัดเลือก ซึ่งไม่ใช่ Leakage เพราะเป็นข้อมูล Train ทั้งหมด)
