"""Intraday Task 4 job (GitHub Actions runs it every 15 minutes).

Per ticker, each run:
  1. fetch finished 15-minute bars
  2. FILL pending orders at the OPEN of the first bar AFTER the decision bar
     (no look-ahead: a decision only knew that bar's close)
  3. run task4_rule.decide() on every finished bar of today not yet decided

Run from the repo root:  python -m live.task4_intraday
"""
import logging
from zoneinfo import ZoneInfo

import pandas as pd

from live import config, task4_rule
from live.db import DataUnavailable, get_client, job_run, upsert
from live.fetch import refresh_intraday
from live.task4_rule import Ctx, adj_to_raw, classify_action, decide

log = logging.getLogger(__name__)


def _ts(x) -> pd.Timestamp:
    """Any timestamp -> tz-aware UTC Timestamp, so comparisons are always safe."""
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _local_date(ts):
    """Bangkok calendar date of a timestamp."""
    return _ts(ts).tz_convert(config.TZ).date()


def position_state(decisions):
    """(position, entry_price) after all real orders so far.
    Skipped rows ('hold') changed nothing. A pending order already counts as the
    position (so the rule doesn't re-decide it) but has no entry price until filled."""
    pos, entry = 0.0, None
    for d in sorted(decisions, key=lambda d: d["bar_ts"]):
        if d["status"] == "skipped":
            continue
        pos = float(d["target_position"])
        entry = float(d["fill_price"]) if pos != 0 and d["status"] == "filled" else None
    return pos, entry


def fill_pending(decisions, bars):
    """Fill each pending decision at the open of the first bar AFTER its bar_ts.
    Why: the decision saw the close of bar k, so the earliest honest price is
    bar k+1's open. A decision on the last bar of the day stays pending until
    the next trading day's first bar. fill_time records the bar actually used
    (cron can be late or skip runs). Returns the rows it changed."""
    touched = []
    for d in decisions:
        if d["status"] != "pending":
            continue
        later = bars[bars["ts"] > d["bar_ts"]]
        if later.empty:
            continue
        nxt = later.iloc[0]                       # bars are sorted by ts
        delta = abs(float(d["target_position"]) - float(d["prev_position"]))
        d.update(status="filled", fill_price=float(nxt["open"]), fill_time=nxt["ts"],
                 fee_est=config.FEE_RATE * delta * float(nxt["open"]))  # per share, display only
        touched.append(d)
    return touched


def decide_bars(ticker, decisions, bars, signals, now):
    """Core logic (pure, no DB). Decide every undecided finished bar of today, in order.
    `decisions` = existing rows for this ticker (mutated). Returns rows to upsert.
    Running it twice gives nothing new the second time (idempotent)."""
    bars = bars.sort_values("ts").reset_index(drop=True)
    today = now.astimezone(ZoneInfo(config.TZ)).date()
    changed = {}

    def mark(rows):
        for r in rows:
            changed[r["bar_ts"]] = r

    mark(fill_pending(decisions, bars))           # e.g. yesterday's last order fills at today's open
    day = bars[bars["ts"].map(_local_date) == today]
    if day.empty:
        return list(changed.values())
    first_ts, today_open = day["ts"].min(), float(day.iloc[0]["open"])
    decided = {d["bar_ts"] for d in decisions}

    for _, bar in day.iterrows():
        if bar["ts"] in decided:
            continue
        mark(fill_pending(decisions, bars))       # entry price must be known before deciding
        pos, entry = position_state(decisions)
        trades = sum(1 for d in decisions
                     if d["status"] != "skipped" and _local_date(d["bar_ts"]) == today)
        ctx = Ctx(ticker=ticker, now=now, price=float(bar["close"]), today_open=today_open,
                  t1_pred_close=signals.get("t1_pred_close"), t2_proba_up=signals.get("t2_proba_up"),
                  t2_threshold=signals.get("t2_threshold"), current_position=pos,
                  entry_price=entry, trades_today=trades, is_first_bar_of_day=bar["ts"] == first_ts)
        target, reason = decide(ctx)
        action = classify_action(pos, target)
        row = dict(ticker=ticker, decided_at=now, bar_ts=bar["ts"], price_seen=float(bar["close"]),
                   t1_pred_close=ctx.t1_pred_close, t2_proba_up=ctx.t2_proba_up,
                   t2_threshold=ctx.t2_threshold, prev_position=pos, target_position=target,
                   action=action, reason=reason,
                   status="skipped" if action == "hold" else "pending",  # holds need no fill
                   fill_price=None, fill_time=None, fee_est=None,
                   rule_name=task4_rule.RULE_NAME, is_backfill=False)
        decisions.append(row)
        changed[row["bar_ts"]] = row
        decided.add(bar["ts"])

    mark(fill_pending(decisions, bars))
    return list(changed.values())


# ---------- database side ----------

def load_signals(client, ticker, today):
    """Today's Task 1/2 forecasts. T1 is converted from the adjusted to the raw price scale."""
    preds = (client.table("predictions").select("task,predicted_value,threshold")
             .eq("ticker", ticker).eq("target_date", today.isoformat()).execute().data)
    by = {p["task"]: p for p in preds}
    out = {"t1_pred_close": None, "t2_proba_up": None, "t2_threshold": None}
    if "t2_direction" in by:
        out["t2_proba_up"] = by["t2_direction"]["predicted_value"]
        out["t2_threshold"] = by["t2_direction"]["threshold"]
    if "t1_price" in by:
        last = (client.table("prices_daily").select("close,close_raw").eq("ticker", ticker)
                .lt("date", today.isoformat()).order("date", desc=True).limit(1).execute().data)
        if last:
            out["t1_pred_close"] = adj_to_raw(by["t1_price"]["predicted_value"],
                                              last[0]["close_raw"], last[0]["close"])
    return out


def process_ticker(client, ticker, bars, now):
    """Load state, run decide_bars, save changes. Returns how many bars today has."""
    rows = (client.table("task4_decisions").select("*").eq("ticker", ticker)
            .order("bar_ts").limit(1000).execute().data)   # ~30 rows/day/ticker, well under 1000
    for r in rows:
        r["bar_ts"] = _ts(r["bar_ts"])
        if r.get("fill_time"):
            r["fill_time"] = _ts(r["fill_time"])
    changed = decide_bars(ticker, rows, bars, load_signals(client, ticker, now.date()), now)
    if changed:
        # 'id' is GENERATED ALWAYS, so never send it; (ticker, bar_ts) identifies the row.
        upsert(client, "task4_decisions",
               [{k: v for k, v in r.items() if k != "id"} for r in changed], "ticker,bar_ts")
    return sum(1 for ts in bars["ts"] if _local_date(ts) == now.date())


def run(client, now=None, refresh=refresh_intraday):
    """One intraday run for every ticker. Writes one job_runs row."""
    now = now or config.bangkok_now()
    with job_run(client, "intraday") as job:
        if not config.is_trading_day(now.date()):
            job.status, job.message = "market_closed", "weekend or SET holiday"
            return
        errors, ok, bars_today = [], 0, 0
        for ticker in config.TICKERS:
            try:
                bars, job.data_source = refresh(client, ticker, now)
                bars_today += process_ticker(client, ticker, bars, now)
                ok += 1
            except DataUnavailable as e:        # one ticker failing must not block the other
                errors.append(f"{ticker}: {e}")
        if errors and not ok:
            raise DataUnavailable("; ".join(errors))
        if errors:
            job.status, job.message = "partial", "; ".join(errors)
        elif bars_today == 0 and now.hour >= 11:  # before ~10:15 there is simply no finished bar yet
            job.status, job.message = "market_closed", "no bars today"


def main():
    logging.basicConfig(level=logging.INFO)
    run(get_client())


if __name__ == "__main__":
    main()