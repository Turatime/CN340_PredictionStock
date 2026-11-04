# CN340 Stock trading: Task 1 live forecast (ADVANC)

Forecasts of the ADVANC morning close (send before 09:30) and the day's close (send before 13:00).

| Where | What |
|---|---|
| `advanc/ml/task1_session/` | ML pipeline, frozen live config (`results/live/config.json`), `predict.py` |
| `advanc/cnn/task1_session/` | CNN on candlestick images (lost to naive on val, not used live) |
| `kbank_intraday/` | Task 2: up / not-up per session (KBANK, ADVANC), `predict.py` and `live.py` for the blind test |
| `kbank/` | KBANK Task 1 work |
| `data/` | TradingView bars (see `data/README.md`) |
| `docs/task1-results.md` | results of every Task 1 set |
| `web/` | dashboard on Vercel, reads `task1_predictions` and `task2_predictions` |
| `supabase/migrations/` | tables `task1_predictions` and `task2_predictions` (run once in the Supabase SQL editor) |

## Live run

`.github/workflows/task1_live.yml` runs `predict.py` for each round on weekdays, commits
`results/live/predictions.csv` and the new bars, then `scripts/sync_to_supabase.py` upserts the
forecasts into `task1_predictions` (and fills the actual price once it is known).
GitHub starts scheduled jobs late, so each round has two crons well before its window; a run that
starts after the fallback time sends naive and turns red. Secrets: `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`.

### Task 2 (blind test 9-13 Nov 2026)

`.github/workflows/task2_live.yml` runs `kbank_intraday/live.py` for KBANK and ADVANC each session on the blind-test
days only (08:30 morning, 12:35 afternoon, with backups): it appends the new 5-minute bars, runs logreg, ann,
cnn and always_not_up, saves `kbank_intraday/results/blind_test/*.json`, and
`scripts/sync_task2_to_supabase.py` upserts them into `task2_predictions`. **Which model is the answer to send
is not decided yet:** set `"submit"` in `kbank_intraday/blind_config.json` before 9 Nov. Until then every model's
P(up) is stored and shown, and no answer is marked. A manual run (Actions, "Task 2 live forecast", Run workflow)
works any day.

```bash
python kbank_intraday/live.py --session morning               # by hand, before 09:30
python kbank_intraday/live.py --session afternoon             # by hand, 12:45-13:00
python -m advanc.ml.task1_session.predict --round morning     # by hand, 09:16-09:30
python -m advanc.ml.task1_session.predict --round afternoon   # by hand, 12:46-13:00
python scripts/sync_to_supabase.py --dry-run
python -m pytest tests -q
```

The earlier paper-trading project (Task 1-4 next-day models, `paper_trading/`) is on the `old` branch.
