# ploy-v2 -- CN340 stock prediction (full rewrite)

Full rewrite of the ADVANC/KBANK price-prediction pipeline, written from
scratch on a new machine (previous work is in `../ploy/`, kept as
reference). Uses the same shared team dataset and train/val/test date
cutoffs as the rest of the team (`data/raw/{ADVANC,KBANK}_full_2021_2026.csv`,
not committed here -- see the team repo root `data/` folder).

## Pipeline order

1. `src/features.py` -- technical indicator feature engineering
   (returns, SMA, volatility, volume ratio, RSI, MACD, Bollinger %B,
   ATR%, day-of-week). Run on the FULL unsplit series (see its docstring
   for why).
2. `src/prepare_dataset.py` -- the important correctness step:
   - Raw `Target_*` columns describe the SAME day's own outcome (not
     tomorrow's) -- shifts them into real next-day labels.
   - Splits into train/val/test with a 1-row embargo GAP at each
     boundary so no shifted target leaks across a split.
   - Writes `data/processed/{TICKER}_{train,val,test}_model.csv`.
3. `src/train_task1_price.py` -- Task 1: next-day closing price
   (regression: Linear Regression, XGBoost, MLP -- predicts % RETURN,
   not raw price, so tree models don't have to extrapolate).
4. `src/train_task2_direction.py` -- Task 2: next-day up/down
   (classification: Logistic Regression, XGBoost, MLP -- class-balanced).
5. `src/train_task3_evenodd.py` -- Task 3: next-day closing price's
   last-digit odd/even (classification, same 3 algorithms).
6. `src/train_task4_trading.py` -- Task 4 (extension): turns Task 1/2's
   winning model's predictions into a position-sizing trading signal
   (continuous size + hurdle-threshold variant), backtested against
   Buy & Hold. See `src/backtest.py`.

Shared helpers: `src/data_utils.py` (load splits, build X/y),
`src/evaluation.py` (metrics), `src/feature_selection.py` (mutual-info
ranked feature selection, count picked on val), `src/tuning.py`
(small hyperparameter sweeps for MLP/XGBoost/Logistic Regression, all
scored on val).

All model selection/tuning uses val only -- test has not been touched.

## Fit discipline

Every model is fit on train ONLY. Val is used for feature selection,
hyperparameter tuning, and choosing the winning algorithm per
ticker/task -- never for fitting. Test is reserved for a single final
evaluation once every model is fixed (team rule).
