# การจูน hyperparameter (Task 1, ADVANC)

## วิธีจูน

- **จูนบนอะไร:** เฉพาะวัน train ตัดเป็น 3 fold เรียงตามวัน (`data/splits.py: day_folds`) fold ที่ i เทรนบนก้อนวันแรกๆ แล้ววัดบนก้อนวันถัดไป วัน val และ test ไม่ถูกใช้ตอนจูนเลย (เช็ก L4 ใน `results/<interval>/checks.md`)
- **วัดด้วยอะไร:** RMSE ของราคาเป็นบาท เฉลี่ย 3 fold (ตัวเดียวกับที่ใช้รายงานผล)
- **ทำไมไม่ใช้ KFold แบบสุ่ม:** ข้อมูลเป็นอนุกรมเวลา แถวติดกันคล้ายกันมาก ถ้าสุ่มแถว ข้อมูลอนาคตจะไปอยู่ในชุดเทรน คะแนนจะดีเกินจริง แบ่งเป็นก้อนวันตามลำดับเวลาตาม Bergmeir, Benítez (2012) "On the use of cross-validation for time series predictor evaluation", *Information Sciences* 191 และ Hyndman, Athanasopoulos *FPP3* หัวข้อ 5.10 (time series cross-validation)
- **ค้นแบบไหน:** grid search เต็ม เพราะแต่ละโมเดลมีพารามิเตอร์สำคัญแค่ 1-4 ตัว และข้อมูลไม่ใหญ่ (2-4 พันแถว)
- **เลือกค่ายังไง: กฎ one-standard-error** ในบรรดาชุดค่าที่ CV RMSE ห่างจากตัวที่ต่ำที่สุดไม่เกิน 1 SE (SE = ส่วนเบี่ยงเบนของ 3 fold / √3) เลือกชุดที่เรียบที่สุด (alpha ใหญ่กว่า, ใบใหญ่กว่า, ต้นตื้นกว่า, เครือข่ายเล็กกว่า) ตาม Hastie, Tibshirani, Friedman (2009) *ESL* หัวข้อ 7.10 และ Breiman et al. (1984) *Classification and Regression Trees* หัวข้อ 3.4
  - **ทำไมเปลี่ยนมาใช้กฎนี้:** รอบแรกเลือกค่าที่ CV ต่ำสุดเป๊ะๆ แล้ว 1m overfit ชัด RandomForest ได้ train 0.630 แต่ val 0.844 บาท ส่วน ANN ได้ val 1.06 บาท แย่กว่า naive (0.922) ส่วนต่าง CV ของชุดค่าที่ดีที่สุดหลายชุดเล็กกว่าความแกว่งระหว่าง fold การเลือกตัวต่ำสุดเลยเป็นการเลือกตามโชคของ fold
  - ตอนนี้ทุกชุดค่ามีคอลัมน์ `lowest_cv` (ตัวที่ CV ต่ำสุด) และ `chosen_1se` (ตัวที่ใช้จริง) ใน `tuning_<model>.csv`
- **หลังจูน:** fit บน train ทั้งหมด → เลือกโมเดลที่ RMSE บน val ต่ำสุด → fit ใหม่บน train + val → ทาย test ครั้งเดียว

ผลการจูนทุกชุดค่าอยู่ใน `results/<interval>/tuning_<model>.csv` (`cv_rmse` = วันที่กันไว้, `fit_rmse` = วันที่ใช้เทรน ถ้าสองค่านี้ห่างกันมากคือ overfit) และกราฟ `results/<interval>/figures/validation_curves.png`

## ปรับอะไร เพราะอะไร ทำไมเป็นเลขนี้

จุดตั้งต้นคือค่าของ ADVANC ใน `origin/main:task1_price/models/model_factory.py` (โปรเจกต์รอบก่อน ซึ่งใช้ข้อมูลรายวัน) แล้วปรับให้เข้ากับข้อมูลรายนาที ข้อสังเกตจากข้อมูลจริงที่ใช้ตัดสินใจทุกตัว: target มีสัญญาณรบกวนสูงมาก ราคาเปลี่ยนทีละ 1 บาท และ **45-47% ของแถว ราคาอีก 15 นาทีเท่าเดิม** (`y_ret_bps = 0`) ค่าที่เลือกจึงเน้นให้โมเดลเรียบ (regularize แรง) มากกว่าให้จำรายละเอียด

| โมเดล | พารามิเตอร์ | ค่าที่ลอง | ทำไมลองช่วงนี้ | ที่มา |
|---|---|---|---|---|
| Ridge | `alpha` | 0.1, 1, 10, 100, 1,000, 10,000 | ไล่แบบ log เพราะผลของ alpha เปลี่ยนตามอันดับขนาด ค่าเริ่มของ sklearn คือ 1 รอบก่อนใช้ 1 (ADVANC) และ 10 (KBANK) จึงครอบทั้งสองฝั่งให้กว้าง | Hoerl, Kennard (1970) "Ridge Regression", *Technometrics* 12(1); Hastie, Tibshirani, Friedman (2009) *ESL* หัวข้อ 3.4.1 |
| RandomForest | `n_estimators` | 300 (ไม่จูน) | ต้นไม้ยิ่งเยอะยิ่งนิ่ง ไม่ทำให้ overfit จึงไม่ต้องจูน 300 พอให้ผลนิ่ง (รอบก่อนใช้ 200 กับ ADVANC) | Probst, Wright, Boulesteix (2019) "Hyperparameters and tuning strategies for random forest", *WIREs Data Mining Knowl. Discov.* 9(3); Breiman (2001) *Machine Learning* 45 |
| RandomForest | `max_depth` | 3, 5, 8 | รอบก่อนใช้ 5 (ADVANC) และ 8 (KBANK) ตื้นไว้กัน overfit | `origin/main` model_factory |
| RandomForest | `min_samples_leaf` | 20, 50, 100, 200 | ใบต้องมีหลายแถวเพื่อเฉลี่ย target ที่เป็นเลขขั้น (0 หรือ ±1 ช่องราคา) ถ้าใบเล็กจะจำค่าสุ่มของ train ค่า default ของ sklearn (1) ใช้กับข้อมูลนี้ไม่ได้ | Probst et al. (2019): min node size เป็นพารามิเตอร์ที่มีผลมากที่สุดเมื่อ target มี noise |
| RandomForest | `max_features` | sqrt, 0.5, 1.0 | สุ่มคอลัมน์ให้ต้นไม้ต่างกัน ลดความสัมพันธ์ระหว่างต้น (รอบก่อนใช้ sqrt) | Breiman (2001); Probst et al. (2019) |
| HistGB | `learning_rate` | 0.02, 0.05, 0.1 | ค่าเล็ก + จำนวนรอบพอเหมาะ = regularize แบบ shrinkage | Friedman (2001) "Greedy Function Approximation", *Annals of Statistics* 29(5) |
| HistGB | `max_depth` | 2, 3, 5 | ต้นตื้น จับ interaction แค่ 2-3 ตัวแปร รอบก่อนใช้ 3 | `origin/main` model_factory (XGBoost depth 3) |
| HistGB | `min_samples_leaf` | 20, 50, 100 | เหตุผลเดียวกับ RF | Ke et al. (2017) "LightGBM", *NeurIPS* (min_data_in_leaf) |
| HistGB | `l2_regularization` | 0, 1 | ลงโทษน้ำหนักใบ (เทียบ `reg_lambda` ของ XGBoost ที่รอบก่อนใช้) | Chen, Guestrin (2016) "XGBoost", *KDD* |
| HistGB | `max_iter` | 200 (ไม่จูน) | ปล่อยให้ learning_rate เป็นตัวคุม | sklearn docs, HistGradientBoostingRegressor |
| ANN (MLP) | `hidden_layer_sizes` | (16,), (32, 16), (64, 32) | เล็กถึงกลาง ข้อมูล 2-4 พันแถว เครือข่ายใหญ่จะจำ train รอบก่อนใช้ (16, 8) กับ ADVANC และ (64, 32, 16) กับ KBANK | `origin/main` model_factory |
| ANN (MLP) | `alpha` (L2 weight decay) | 0.01, 0.1, 1, 10 | ค่าเริ่มของ sklearn (0.0001) แทบไม่ regularize รอบก่อนใช้ 0.5 และ 1.0 จึงไล่รอบๆ นั้นแบบ log | Goodfellow, Bengio, Courville (2016) *Deep Learning* หัวข้อ 7.1 |
| ANN (MLP) | early stopping | เปิด, กัน 15% ของชุดเทรน, หยุดถ้า 20 รอบไม่ดีขึ้น | กันเทรนนานจน overfit (สังเกตตอนรันโหมด `--fast`: ANN บน 1m ได้ train 0.66 แต่ val 1.05 บาท) | Goodfellow et al. (2016) หัวข้อ 7.8 |
| ANN (MLP) | `max_iter` | 500 → 1000 | รอบแรก 500 รอบบางชุดค่ายังไม่หยุดเอง (sklearn เตือน ConvergenceWarning) เพิ่มเพื่อให้ early stopping เป็นตัวหยุด ไม่ใช่เพดานรอบ | sklearn docs, MLPRegressor |
| ANN (MLP) | `learning_rate_init` | 0.001 (ไม่จูน) | ค่ามาตรฐานของ Adam | Kingma, Ba (2015) "Adam", *ICLR* |
| ทุกโมเดล | target | ผลตอบแทนเป็น bps ไม่ใช่ราคา | ราคาเลื่อนระดับตามเวลา ผลตอบแทนไม่เลื่อน และมีขนาดหลักสิบ เหมาะกับ ANN | ดู `features/README.md` หัวข้อ Target |
| ทุกโมเดล | `random_state` | 0 | ให้รันซ้ำได้ผลเดิม | แผน 1m หัวข้อ Global Constraints |

XGBoost และ CatBoost ของรอบก่อนไม่ได้ใช้ เพราะแผนกำหนดให้ใช้ scikit-learn อย่างเดียว (ผลรอบก่อนเปลี่ยนเมื่อ xgboost เปลี่ยนเวอร์ชัน) และใช้ HistGradientBoosting ซึ่งเป็น gradient boosting แบบเดียวกับ LightGBM แทน

## ค่าที่ได้จริงจากการรันล่าสุด

ตารางนี้ `run.py` เขียนให้อัตโนมัติ (`cv_rmse` = RMSE บนวันที่กันไว้ใน train, `fit_rmse` = บนวันที่ใช้เทรน)

<!-- AUTO:TUNING:START -->
| interval | model | chosen params (1-SE rule) | cv_rmse | lowest cv_rmse | fit_rmse | combos tried |
|---|---|---|---|---|---|---|
| 1m | Ridge | alpha=10000.0 | 0.7914 | 0.7527 | 0.7620 | 6 |
| 1m | RandomForest | max_depth=3, min_samples_leaf=200, max_features=0.5 | 0.7464 | 0.7202 | 0.7222 | 36 |
| 1m | HistGB | learning_rate=0.02, max_depth=2, min_samples_leaf=100, l2_regularization=1.0 | 0.7223 | 0.7195 | 0.6638 | 54 |
| 1m | ANN | hidden_layer_sizes=(16,), alpha=10.0 | 0.7496 | 0.7476 | 0.6826 | 12 |
| 5m | Ridge | alpha=1000.0 | 0.7466 | 0.7399 | 0.8399 | 6 |
| 5m | RandomForest | max_depth=3, min_samples_leaf=200, max_features=1.0 | 0.7393 | 0.7300 | 0.8278 | 36 |
| 5m | HistGB | learning_rate=0.02, max_depth=2, min_samples_leaf=100, l2_regularization=1.0 | 0.7333 | 0.7320 | 0.8064 | 54 |
| 5m | ANN | hidden_layer_sizes=(16,), alpha=10.0 | 0.7395 | 0.7386 | 0.8263 | 12 |
<!-- AUTO:TUNING:END -->
