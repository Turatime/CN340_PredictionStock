-- Task 2 live forecasts: will the session close above its open? (KBANK, blind test 9-13 Nov 2026)
-- Run once in the Supabase SQL editor. Written by scripts/sync_task2_to_supabase.py. Safe to re-run.

create table if not exists task2_predictions (
  ticker text not null,
  target_date date not null,
  session text not null check (session in ('morning', 'afternoon')),
  made_at timestamptz not null,
  n_train integer,                  -- earlier sessions the models were trained on
  train_share_up numeric,           -- share of those that closed up
  p_logreg numeric, p_ann numeric, p_cnn numeric,            -- P(up) of each model
  up_logreg boolean, up_ann boolean, up_cnn boolean,         -- each model's answer (P > 0.5)
  submit_model text,                -- model chosen in kbank_intraday/blind_config.json (null = not chosen yet)
  answer_up boolean,                -- the answer to submit (null while submit_model is null)
  session_open numeric,             -- filled after the session is over
  session_close numeric,
  actual_up boolean,
  synced_at timestamptz not null default now(),
  primary key (ticker, target_date, session)
);

create index if not exists task2_predictions_date_idx on task2_predictions (target_date desc);

alter table task2_predictions enable row level security;
drop policy if exists "anon read task2_predictions" on task2_predictions;
create policy "anon read task2_predictions" on task2_predictions for select to anon using (true);
