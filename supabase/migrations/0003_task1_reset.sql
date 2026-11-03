-- Task 1 live forecasts (ADVANC, two rounds a day). Run once in the Supabase SQL editor.
-- 1) empties the tables of the earlier paper-trading project (rows only, the tables stay)
-- 2) creates task1_predictions, written by scripts/sync_to_supabase.py
-- Safe to re-run.

do $$
declare t text;
begin
  foreach t in array array[
    'prices_daily', 'prices_intraday', 'predictions', 'task4_decisions', 'model_runs', 'job_runs',
    'portfolio_state', 'trading_ledger', 'daily_signals', 'predictions_log', 'model_benchmarks'
  ] loop
    if to_regclass('public.' || t) is not null then
      execute format('truncate table %I restart identity', t);
    end if;
  end loop;
end $$;

create table if not exists task1_predictions (
  ticker text not null,
  target_date date not null,
  round text not null check (round in ('morning', 'afternoon')),
  made_at timestamptz not null,       -- when predict.py produced it (Bangkok time in the CSV)
  base numeric,                       -- price the move is measured from
  steps integer,                      -- whole price steps above (+) or below (-) the base
  predicted_price numeric not null,   -- the price to send
  method text,                        -- model used, or naive / naive-fallback
  note text,                          -- why a fallback happened, if it did
  actual_price numeric,               -- filled after the round is over
  abs_error numeric,
  synced_at timestamptz default now(),
  primary key (ticker, target_date, round)
);

create index if not exists idx_task1_pred_date on task1_predictions (target_date desc, round);

alter table task1_predictions enable row level security;
drop policy if exists "anon read task1_predictions" on task1_predictions;
create policy "anon read task1_predictions" on task1_predictions for select using (true);
-- writes come from GitHub Actions with the service_role key, which bypasses RLS
