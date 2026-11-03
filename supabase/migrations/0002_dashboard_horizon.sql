-- Dashboard support for the paper-trading pipeline (run after 0001). Safe to re-run.

-- predictions: keep Next-Day (primary) and Same-Day (secondary) forecasts side by side
alter table predictions add column if not exists horizon text not null default 'next_day';
alter table predictions drop constraint if exists predictions_horizon_check;
alter table predictions add constraint predictions_horizon_check check (horizon in ('next_day', 'same_day'));
alter table predictions drop constraint if exists predictions_ticker_target_date_task_key;
alter table predictions drop constraint if exists predictions_ticker_target_date_task_horizon_key;
alter table predictions add constraint predictions_ticker_target_date_task_horizon_key
  unique (ticker, target_date, task, horizon);

-- job_runs: the GitHub Actions workflow runs once a day after the close
alter table job_runs drop constraint if exists job_runs_job_check;
alter table job_runs add constraint job_runs_job_check
  check (job in ('weekly', 'morning', 'intraday', 'backfill', 'daily'));

-- predictions_log: Task 1 price rounded to the SET tick grid + its error (exact match = correct)
alter table predictions_log add column if not exists predicted_close_tick numeric;
alter table predictions_log add column if not exists tick_error_thb numeric;
