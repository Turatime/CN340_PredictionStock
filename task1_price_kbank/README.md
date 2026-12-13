# Task 1 (price): KBANK

Forecasts the price of the morning close (sent before 09:30) and of the full-day close (sent before 13:00).

**What is sent:** the CNN in the morning, the ANN in the afternoon.

| Round | Model | RMSE ÷ RMSE of the base price, 184 days | Same, 10 later days | Sent |
|---|---|---|---|---|
| morning | HistGB | 0.993 | 0.971 | |
| morning | **CNN** | **0.988** | 0.876 | yes |
| afternoon | **ANN** | **1.067** | 1.000 | yes |
| afternoon | CNN | 1.022 | 1.023 | |

Below 1 is better than sending the base price unchanged. All numbers: `results/scores.csv`. 

The afternoon ANN uses its full predicted move, so its price differs from the base price on 43% of the days. Shrunk toward the
base it scored 1.003, but only because it sent the base price on 94% of the days. The CNN scores 1.022 and differs on 14%.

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
python -m task1_price_kbank.predict --round morning       # or afternoon; add --dry-run to log nothing
python -m task1_price_kbank.train                         # trains only the models that are sent
python -m task1_price_kbank.ml.evaluate                   # scores again (1-2 minutes; cnn.evaluate takes hours)
```
