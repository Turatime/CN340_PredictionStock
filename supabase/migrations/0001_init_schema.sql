-- CN340 live prediction log: schema + RLS. Run once in the Supabase SQL editor.
-- Safe to re-run (IF NOT EXISTS / ON CONFLICT everywhere).

create table if not exists prices_daily (
  ticker text not null, date date not null,
  open numeric, high numeric, low numeric,
  close numeric,       -- adjusted close (used for features/returns)
  adj_close numeric,
  close_raw numeric,   -- unadjusted close (display, Task 3 label, fills)
  volume bigint, source text, fetched_at timestamptz default now(),
  primary key (ticker, date)
);

create table if not exists prices_intraday (
  ticker text not null, ts timestamptz not null,
  open numeric, high numeric, low numeric, close numeric,
  volume bigint, source text,
  primary key (ticker, ts)
);

create table if not exists predictions (
  id bigint generated always as identity primary key,
  ticker text not null, target_date date not null,
  task text not null check (task in ('t1_price','t2_direction','t3_parity')),
  predicted_value numeric,  -- T1 price, T2 proba_up, T3 P(even)
  predicted_label text,     -- up/down, even/odd
  threshold numeric, model_version text,
  is_backfill boolean not null default false,
  created_at timestamptz default now(),
  actual_value numeric, actual_label text,
  is_correct boolean, abs_error numeric,
  unique (ticker, target_date, task)   -- makes morning job idempotent (upsert)
);

create table if not exists task4_decisions (
  id bigint generated always as identity primary key,
  ticker text not null,
  decided_at timestamptz not null default now(),  -- real run time (cron can be late)
  bar_ts timestamptz not null,                    -- bar the decision was based on
  price_seen numeric, t1_pred_close numeric,
  t2_proba_up numeric, t2_threshold numeric,
  prev_position numeric, target_position numeric,
  action text check (action in ('buy','sell','short','cover','hold')),
  reason text,
  status text not null default 'pending' check (status in ('pending','filled','skipped')),
  fill_price numeric, fill_time timestamptz, fee_est numeric,
  rule_name text, is_backfill boolean not null default false,
  unique (ticker, bar_ts)  -- one decision per bar, so re-runs don't duplicate
);

create table if not exists model_runs (
  id bigint generated always as identity primary key,
  ticker text not null, task text not null, model_version text not null,
  trained_at timestamptz default now(),
  data_start date, data_end date, winner text,
  params jsonb, selected_features jsonb, inner_val_metrics jsonb,
  threshold numeric, storage_path text,
  unique (ticker, task, model_version)
);

create table if not exists job_runs (
  id bigint generated always as identity primary key,
  job text not null check (job in ('weekly','morning','intraday','backfill')),
  started_at timestamptz not null default now(), finished_at timestamptz,
  status text check (status in ('ok','failed','market_closed','partial')),
  data_source text, message text
);

create index if not exists idx_pred_lookup on predictions (ticker, target_date desc);
create index if not exists idx_t4_lookup on task4_decisions (ticker, bar_ts desc);
create index if not exists idx_jobs_time on job_runs (started_at desc);

-- RLS: on for every table; anon may only SELECT. The service_role key
-- (used by GitHub Actions) bypasses RLS, so it needs no write policy.
do $$
declare t text;
begin
  foreach t in array array['prices_daily','prices_intraday','predictions',
                           'task4_decisions','model_runs','job_runs'] loop
    execute format('alter table %I enable row level security', t);
    execute format('revoke all on %I from anon, authenticated', t);
    execute format('grant select on %I to anon, authenticated', t);
    execute format('drop policy if exists "public read" on %I', t);
    execute format('create policy "public read" on %I for select to anon, authenticated using (true)', t);
  end loop;
end $$;

-- Private bucket for model files (no policies = only service_role can access).
insert into storage.buckets (id, name, public) values ('models','models',false)
on conflict (id) do nothing;