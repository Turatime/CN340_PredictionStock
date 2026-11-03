# Task 1 session close (ADVANC): clean split, re-selection, live predictor

Date: 2026-10-29. Approved in chat by the user ("แก้ให้หมดเลย").

## Why

A review found selection leakage: the live features and hyperparameters were chosen with
data up to 2026-04-29, while the 120-day val used to pick the live method starts
2026-02-03. On val days not used in selection the afternoon HistGB step model is 0.991 of
naive (test 0.997, no better than random timing), not 0.958. The old test (2026-07-31 to
10-28) was looked at about 100 times. The competition is 9-13 Nov 2026 and scores RMSE of
the submitted prices over both rounds every day.

## Goals

1. One split, used everywhere (ML and CNN, both rounds):
   - train: target days up to 2026-04-29. Every choice is made here with walk-forward CV
     inside train: bar interval, feature groups, features, hyperparameters, the move
     threshold, probability calibration, CNN learning rate and number of bars, CNN early
     stopping.
   - val: 2026-04-30 to 2026-10-28 (about 125 days), walk-forward (refit every 5 days on
     all earlier days, hyperparameters re-tuned inside each refit's own past). Used only to
     pick one method per round among at most about five finalists.
   - test: 2026-10-29 onward (dry run to 11-06, then the competition week). Config is
     frozen before it; nothing is chosen on it.
2. Forecasts stay whole price steps (1 baht for ADVANC 200-400): classifier on the move in
   steps from the base, answer = whole number of steps nearest the expected move, tie
   toward the base, unless a tuned threshold says otherwise (threshold tuned in train).
3. Fixes: `price_at` on an empty source; stale config (`SEND_NAIVE`, `ROUND_TO_TICK`,
   `PICK_OVERRIDE`, `pick.json` pointing at 5m); `chosen_model.json` holding regression
   params; the "ML 1m" label in the interval study when no 1m feature was selected;
   README sections that contradict each other.
4. Live predictor: `python -m advanc.ml.task1_session.predict --round morning|afternoon`
   fetches the latest bars from TradingView (free feed, 15-minute delay), refits on all
   data up to the forecast time with the frozen config, prints the price to send and
   appends it to a CSV. A daily fetch script for the needed sources.

## Non-goals

- Supabase logging, web tab, scheduling (user: not now).
- Task 2, KBANK.

## Anti-goals

- Any choice made on val that is not one of the listed finalists, or any choice made on test.
- Reporting val numbers of a model whose features or parameters saw val days.

## Decided

- Split dates above (user approved).
- The afternoon Logit step model is a finalist, not a fixed choice; val decides.
- CNN early stopping uses the last 20% of train days, never val.

## Left to the builder

- Candidate grids, inner CV folds (3 expanding folds as now), finalists per round, CNN
  bar counts to try (e.g. 30 and 60), how the live predictor stores its CSV.
