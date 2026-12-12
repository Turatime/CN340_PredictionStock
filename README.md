# CN340 Stock trading: forecasting ADVANC and KBANK

Team: Turatorn Pandumrong, Naruedee Thienchuboon, Napattira Loaklemhung.
Final presentation: 16 Nov 2026. Live dashboard: <https://cn340.vercel.app/> (the **ผลสุดท้าย** tab is the final result).

## What the project does

We forecast two SET50 stocks, **ADVANC** (telecom) and **KBANK** (bank), session by session, from 5-minute bars.

| Task | Question | Sent | Score |
|---|---|---|---|
| **Task 1** | Close price of the morning session and of the full day | before 09:30 and before 13:00 | RMSE ÷ naive RMSE (below 1 beats naive) |
| **Task 2** | Does each session close above its open (up / not up)? | before 09:30 and before 13:00 | accuracy, F1, MCC against "always not up" |

Naive = send the base price unchanged (morning: yesterday's close, afternoon: this morning's close).
Work was done on 184 development days (20 Jan to 28 Oct 2026) with 5 time-ordered folds and 10 untouched days,
then a live **blind test on 9-13 Nov 2026** (20 forecasts per task).

## Final result (short)

| | Development | Blind test 9-13 Nov |
|---|---|---|
| Task 1 | best ML ratio: ADVANC AM 0.999, PM 0.970; KBANK AM 0.993, PM 1.000. CNN 0.985-1.034, never passed the send rule | ratio to naive **1.026** over 20 forecasts (RMSE 2.80 vs 2.73 baht). ADVANC 1.087, KBANK 1.000 (sent naive) |
| Task 2 | 194 sessions: no model beats "always not up" (66.0%); best Logistic 57.2%, MCC +0.105 | sent 12/20 right (60%). "Always not up" 12/20, ANN 13/20, CNN 12/20, Logistic 9/20 |

In one line: no model beats naive with significance. The one signal, ADVANC afternoon (0.970 in development), did not hold
on the 5 blind days (1.581). Day-by-day tables are on the dashboard and in the slides.

## How each task works

**Task 1 (`task1_ml/`, `task1_cnn/`)** target = move in bps, sent price = `round_to_tick(base + λ × move)`, λ in {0, .25, .5, .75, 1}.
44 (morning) / 57 (afternoon) candidate features, de-duplicated at |corr| 0.8, capped at 5 by forward + backward selection with a 5-day embargo.
Six models (Ridge written in NumPy, RandomForest, HistGB, ANN, Ensemble, StepLogit), lookback W picked on 5 folds, walk-forward refit every 5 days.
A candlestick-image CNN (30 bars as a 32×90 picture) is sent only if it beats naive by more than 1 SE and beats ML; the rule was written before the results (`task1_cnn/DECISION.md`).
Live ADVANC uses ML; live KBANK sends naive.

**Task 2 (`kbank_intraday/`)** 5 features known before the send time, three models (Logistic 6 parameters, ANN 57, 1-D CNN 289), walk-forward from 35 days with a 5-day embargo,
compared with always-not-up, always-up, previous label and random baselines.

## Where things are

| Path | What is in it |
|---|---|
| `web/` | The dashboard on Vercel (static HTML/JS, no build). `index.html` router, `tabs/final.js` + `data/final.js` final results (numbers from the slides), `tabs/overview.js` + `tabs/log.js` live forecasts read from Supabase, `data/val.js` development table |
| `task1_ml/` | Task 1 ML for both stocks: `core.py` (folds, ratio), `features.py`, `ridge.py`, `walkforward.py`, `window.py` (lookback), `refit_step.py`, `fold_sensitivity.py`, `report.py`. Results in `results/` (`REPORT.md`), flow in `FLOW.md` |
| `task1_cnn/` | Task 1 CNN on candlestick images: `data.py`, `model.py`, `engine.py`, `walkforward.py`, `window.py`, `predict.py`. `DECISION.md` is the send rule, `results/REPORT.md` the outcome |
| `kbank_intraday/` | Task 2 for ADVANC and KBANK: `dataset.py`, `run_wfv.py`, `tune_wfv.py`, `audit.py`, `verify_results.py`, `predict.py`, `live.py`, `blind_config.json`. `results/SUMMARY.md` is the 194-session result, `results/blind_test/` one file per stock, day and round, `results/blind_test_ontime/` the forecasts sent on time. `experiments/` holds the lookback sweep and the candle-image CNN |
| `advanc/ml/task1_session/` | The live ADVANC Task 1 forecast: `predict.py`, frozen config `results/live/config.json`, forecast log `results/live/predictions.csv`, validation `results/live/VAL.md` |
| `advanc/cnn/`, `advanc/ml/task1_price/` | Earlier ADVANC work kept for reference |
| `kbank/` | KBANK Task 1: `task1_live/predictions.csv` (naive forecast log) and earlier MLP/CNN work in `task1_session/` |
| `predict_next_day.py` | Demo: Task 1 prices and Task 2 up / not up for the next trading day, made after the close without world-market features (Task 2 afternoon is an estimate). Writes only to `task1_ml/results/next_day/` |
| `data/` | TradingView bars (1m, 5m, 15m, 30m, 1h), SET50 and sector indices, world markets, `dividends.csv` (ADVANC only, on purpose). See `data/README.md` |
| `scripts/` | `fetch_intraday.py` (pull new bars), `sync_to_supabase.py`, `sync_task2_to_supabase.py` (write forecasts to the database), `kbank_task1_naive.py`, `live_check.py` (blind test against actual prices) |
| `tests/` | pytest for all of the above, including the leakage tests (`tests/task1_ml/test_leakage.py`) |
| `docs/` | `task1-results.md` (every Task 1 set), `live-check.md`, `qa-defense.md` (answers for the professor's questions), `feedback/` (professor's comments), `superpowers/` (design specs and plans) |
| `supabase/migrations/` | Tables `task1_predictions` and `task2_predictions` (run once in the Supabase SQL editor) |
| `.github/workflows/` | `task1_live.yml`, `task2_live.yml`, `sync_supabase.yml` |
| `vercel.json`, `.vercelignore` | Vercel serves only `web/` |

## Live system

GitHub Actions run `predict.py` (Task 1) and `kbank_intraday/live.py` (Task 2) each session, commit the forecast logs and new bars,
and `scripts/sync_*_to_supabase.py` upsert them into Supabase; the dashboard reads the tables with the public anon key.
GitHub started scheduled jobs 5-8 hours late during the blind test (only 8 of 20 forecasts were on time), so rows made after the
deadline are marked `replay` and the on-time runs were done by hand.

Secrets (`SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`) live in the repository settings. `web/config.js` holds only the anon key.

## Run it

```bash
pip install -r requirements.txt                              # add requirements-cnn.txt for the CNNs
python -m pytest tests -q                                    # tests, including leakage checks
python -m advanc.ml.task1_session.predict --round morning    # live Task 1 by hand (09:16-09:30)
python -m advanc.ml.task1_session.predict --round afternoon   # (12:46-13:00)
python kbank_intraday/live.py --session morning              # live Task 2 by hand
python kbank_intraday/live.py --session afternoon
python predict_next_day.py --fetch                           # next-day demo, after 16:56
python scripts/sync_to_supabase.py --dry-run                 # check what would be written
python -m task1_ml.report                                    # rebuild task1_ml/results/REPORT.md
```

Preview the dashboard locally: `cd web && python -m http.server 8000`.

## Limits we state

- The window W and the model were chosen on the same 184 days that measure them; v3 of the features was written after seeing v2.
- Only 10 untouched days, and 20 blind-test forecasts per task: one session moves accuracy by 5 points.
- No KBANK dividends (XD) in `data/dividends.csv`; the blind-test window has no KBANK XD.
- Sharpe, drawdown and Buy and Hold are not computed: the competition asks for forecasts, not a trading strategy.

The earlier paper-trading project (Task 1-4 next-day models) is on the `old` branch.
