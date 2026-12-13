# Task 1 (price): ADVANC

Forecasts the price of the morning close (sent before 09:30) and of the full-day close (sent before 13:00).

**What is sent:** HistGB (gradient boosting), both rounds.

| Round | Model | RMSE ÷ RMSE of the base price, 184 days | Same, 10 later days | Sent |
|---|---|---|---|---|
| morning | **HistGB** | **0.996** | 0.985 | yes |
| morning | CNN | 1.061 | 1.045 | |
| afternoon | **HistGB** | **0.955** | 0.905 | yes |
| afternoon | CNN | 1.037 | 1.062 | |

Below 1 is better than sending the base price unchanged. All numbers: `results/scores.csv`. 

```
config.py      stock, windows, which model is sent
ml/            data.py (bars → days) · features.py · rows.py (one row per day) · engine.py (the method) · evaluate.py
cnn/           images.py (candlestick pictures) · network.py (the CNN) · evaluate.py
model/         the models that are sent + info.json (what each file is, inputs, training days, score)
train.py       train on every day so far, save into model/
predict.py     the live forecast
results/       scores, forecasts of the 184 days, live/predictions.csv = every forecast logged
```

Normal use is `python predict_all.py` in the folder above: it asks this folder's model together with the other three.
Only this folder:

```bash
python -m task1_price_advanc.predict --round morning       # or afternoon; add --dry-run to log nothing
python -m task1_price_advanc.train                         # trains only the models that are sent
python -m task1_price_advanc.ml.evaluate                   # scores again (1-2 minutes; cnn.evaluate takes hours)
```
