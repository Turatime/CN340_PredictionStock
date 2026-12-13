# CN340 Stock trading: forecasting ADVANC and KBANK

Team: Turatorn Pandumrong, Naruedee Thienchuboon, Napattira Loaklemhung.
Final presentation: 16 Nov 2026. Web page: <https://cn340.vercel.app/>.

## What the project does

We forecast two SET50 stocks, **ADVANC** (telecom) and **KBANK** (bank), session by session, from 5-minute bars.

- **Task 1:** the price of the morning close and of the full-day close. Score: RMSE ÷ RMSE of sending the base price
  unchanged (yesterday's close, or this morning's close). Below 1 is better.
- **Task 2:** does each session close above its open (up / not up)? Score: accuracy, F1, MCC.

Both are sent before 09:30 (morning) and before 13:00 (afternoon).

## How to use

### 1. Set up (once)

Needs Python 3.9 to 3.12 (torch 2.2.2 does not install on newer versions).

```bash
cd "Stock trading"
python3.12 -m venv .venv
source .venv/bin/activate          # run this line again in every new terminal
pip install -r requirements.txt -r requirements-cnn.txt -r requirements-dev.txt
```

### 2. Forecast, twice every trading day

```bash
python predict_all.py
```

| Run it at | Answers | Why then |
|---|---|---|
| 09:16-09:30 | morning: price at the morning close, up / not up | prices come 15 minutes late, and the ADVANC price uses world markets up to 09:00 |
| 12:46-13:00 | afternoon: price at the day's close, up / not up | the last morning bar arrives at about 12:46 |

It takes about 25 seconds: it downloads the newest prices, asks the saved models, prints the answers, adds them to the logs
and updates the table of the web page. It also fills in the real result of earlier forecasts. It never retrains a model.

- **Run again:** fine. The last answer before the deadline (09:30 or 13:00) counts.
- **Too late:** the answer uses only prices known before the deadline, is marked ย้อนหลัง (late), and never replaces one made in time.
- **After 16:55 or at the weekend:** it answers the morning of the next weekday. Run it again at 09:16, the ADVANC price can change overnight.
- `--dry-run` only prints the answers. `--no-fetch` works without internet, on the prices already in `data/`.

### 3. See the results

```bash
python scripts/serve_web.py        # then open http://localhost:8000, stop with Ctrl+C
```

- **ผลที่เคยทำนาย:** every forecast with the real result, newest first, ten rows a page. On top: RMSE and right / wrong for each round.
- **ผล blind test:** the 20 sessions of 9-13 Nov 2026 with all scores.

Refresh the page after a forecast. The pages do not name models on purpose; see "Result presented on 16 Nov 2026" for what
produced the blind-test answers.

### The public page

<https://cn340.vercel.app/> reads the same file, `web/data/history.json`, from the `main` branch. There is no database: the log is
kept in git. To forecast and update the public page in one go:

```bash
python predict_all.py --push
```

It commits only the prices and logs, takes in what team mates pushed, and pushes to `main`. If that fails (no internet, another
branch) the answers are still saved on this computer; run it again later.

### 4. Retrain, about once a week

`predict_all.py` says so when a model has not seen the last 5 trading days. Do it after 16:55, not in the minutes before a deadline.

```bash
python -m task1_price_advanc.train
python -m task1_price_kbank.train          # a few minutes, it has a CNN
python -m task2_UpDown_advanc.train
python -m task2_UpDown_kbank.train
```

### When something goes wrong

| Message | What to do |
|---|---|
| `ModuleNotFoundError` | run `source .venv/bin/activate` first |
| ยังไม่มีราคาช่วง 12:25 / 16:35 | the price has not arrived: wait a minute and run again. If it stays, the market is closed that day |
| ทำนายได้หลัง 12:46 น. | too early for the afternoon round |
| ระวัง: ดึงราคาใหม่ไม่ได้ ... | the download failed and old prices were used: check the internet and run again |

### Other commands

```bash
python -m pytest tests -q                                  # all tests, about 3 minutes
python -m task1_price_advanc.predict --round morning       # one stock and task; retrains an old model by itself
python -m task2_UpDown_kbank.predict --session morning     # the same for Task 2; trains before every answer
python scripts/export_history.py                           # only rebuild the table of the web page from the logs
```

## Folders

Every task and stock has its own folder, and each folder works on its own: data code, ML, CNN, trained models, results.

```
task1_price_advanc/    ml/  cnn/  model/  results/   train.py  predict.py
task1_price_kbank/     ml/  cnn/  model/  results/   train.py  predict.py
task2_UpDown_advanc/   ml/  cnn/  model/  results/   train.py  predict.py  evaluate.py
task2_UpDown_kbank/    ml/  cnn/  model/  results/   train.py  predict.py  evaluate.py

predict_all.py         every forecast of the next trading day in one command

data/       price bars from TradingView, dividends.csv (ADVANC only, on purpose)
scripts/    fetch_intraday.py (download new bars), export_history.py (logs → web page), serve_web.py (open it locally)
web/        the web page (static): index.html (every forecast and its result), blind-test.html (results of 9-13 Nov)
tests/      pytest, including the checks that no feature reads future bars
docs/       reports, Q&A, the professor's comments (written before this layout; old paths are in commit ff6ea73)
.github/workflows/   scheduled runs (switched off)
```

The code of the two stocks is the same except `config.py`. A fix in one folder has to be copied to the other.

## Which model is sent

| | Morning | Afternoon |
|---|---|---|
| Task 1 ADVANC | HistGB, ratio 0.996 | HistGB, ratio 0.955 |
| Task 1 KBANK | CNN, ratio 0.988 | ANN, ratio 1.067 |
| Task 2 ADVANC | Logistic, accuracy 56.1% | Logistic, accuracy 66.7% |
| Task 2 KBANK | Logistic, accuracy 43.9% | CNN, accuracy 64.3% |

Change it in `SEND` in the folder's `config.py`. The base price and "always not up" are never sent
in place of a model: if no Task 1 model can run, the run fails and nothing is logged. A model's own price can still equal the
base price when its move is smaller than half a price tick. For Task 2 "always not up" is still more accurate than every model (61.0% mornings, 71.4% afternoons).

**Check on new days** (data nobody had when the models were chosen): only Task 1 KBANK afternoon and Task 2 ADVANC morning
beat the simple answer.

| | Morning | Afternoon |
|---|---|---|
| Task 1 ADVANC, 12 Nov - 11 Dec, 20 days | 1.018 | 1.057 |
| Task 1 KBANK, same days | 1.027 | 0.977 (moved on 6 days) |
| Task 2 ADVANC, 16 Nov - 11 Dec, 18 days | 66.7% (always not up 55.6%) | 38.9% (66.7%) |
| Task 2 KBANK, same days | 44.4% (77.8%) | 55.6% (61.1%) |

`model/` holds only the models that are sent. `model/info.json` says which file each round uses, its inputs, training days and
score.

## Result presented on 16 Nov 2026

These are the models sent during the blind test, before this folder layout (KBANK Task 1 sent the base price, Task 2 sent
"not up" in 18 of the 20 sessions). The code behind them is in commit `ff6ea73`.

| | Development | Blind test 9-13 Nov |
|---|---|---|
| Task 1 | best ML ratio: ADVANC AM 0.999, PM 0.970; KBANK AM 0.993, PM 1.000. CNN 0.985-1.034, never passed the send rule | ratio to naive **1.026** over 20 forecasts (RMSE 2.80 vs 2.73 baht). ADVANC 1.087, KBANK 1.000 (sent naive) |
| Task 2 | 194 sessions: no model beats "always not up" (66.0%); best Logistic 57.2%, MCC +0.105 | sent 12/20 right (60%). "Always not up" 12/20, ANN 13/20, CNN 12/20, Logistic 9/20 |

In one line: no model beats naive with significance. The one signal, ADVANC afternoon (0.970 in development), did not hold
on the 5 blind days (1.581). Day-by-day tables are on the web page and in the slides.

## Scheduled runs (switched off)

`.github/workflows/task1_live.yml` and `task2_live.yml` can make the same forecasts on GitHub. They were switched off after
19 Nov 2026: GitHub often starts scheduled jobs hours late, after the deadline. Use `predict_all.py` instead.

## Limits we state

- Models, windows and the Task 1 rule "use the full predicted move" (ADVANC) were chosen on the same days that measure them.
- No KBANK dividends (XD) in `data/dividends.csv`.
- Until December 2026 the Task 1 parameter search had a bug: it always kept the first value of the grid. Those fixed values
  are the ones used now; a working search scored worse on all four stock and round pairs.
