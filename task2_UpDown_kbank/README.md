# Task 2 (up / not up): KBANK

Does the session close above its open? One answer before 09:30 (morning) and one before 13:00 (afternoon).

**What is sent:** logistic regression in the morning, the CNN in the afternoon.

| Session | Model | Accuracy | F1 (up) | MCC | Sent |
|---|---|---|---|---|---|
| morning | **Logistic** | **43.9%** | 0.38 | -0.12 | yes |
| morning | CNN | 43.9% | 0.30 | -0.17 | |
| morning | always not up | 61.0% | 0 | 0 | |
| afternoon | Logistic | 57.1% | 0.40 | +0.09 | |
| afternoon | **CNN** | **64.3%** | 0.35 | +0.10 | yes |
| afternoon | always not up | 71.4% | 0 | 0 | |

41 morning and 42 afternoon test days up to 28 Oct 2026, trained again before every day. "Always not up" is only a
reference: it has the highest accuracy because most sessions do not close up, but it never finds an up session (F1 = 0).

```
config.py      stock, which model is sent
dataset.py     5-minute bars → one row per session
ml/model.py    logistic regression on 5 features
cnn/model.py   1-D CNN on the 5-minute bars
model/         the models that are sent + info.json (what each file is, inputs, training days, score)
train.py       train on every session so far, save into model/
predict.py     the live answer (trains first, as in evaluate.py)
evaluate.py    the day-by-day scores
results/       scores, predictions, blind_test/ (9-13 Nov 2026), live/ (answers after that)
```

Normal use is `python predict_all.py` in the folder above: it asks this folder's model together with the other three.
Only this folder:

```bash
python -m task2_UpDown_kbank.predict --session morning      # or afternoon; add --dry-run to log nothing
python -m task2_UpDown_kbank.train                          # trains only the models that are sent
python -m task2_UpDown_kbank.evaluate
```
