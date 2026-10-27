# Intraday data

Source: TradingView (SET, regular session, split-adjusted). Timezone: Asia/Bangkok (+07:00).

| File | Bars | Trading days | Frequency | Period |
|---|---|---|---|---|
| `ADVANC_1m.csv` | 5,338 | 18 | 1 minute | 2026-09-28 09:58 to 2026-10-26 16:38 |
| `KBANK_1m.csv` | 5,300 | 18 | 1 minute | 2026-09-28 09:58 to 2026-10-26 16:38 |
| `ADVANC_5m.csv` | 5,042 | 80 | 5 minutes | 2026-06-29 09:55 to 2026-10-26 16:35 |
| `KBANK_5m.csv` | 5,039 | 80 | 5 minutes | 2026-06-29 09:55 to 2026-10-26 16:35 |

Columns: `datetime,open,high,low,close,volume`. The timestamp is the bar's start time (a 5-minute bar at 10:00 covers 10:00:00-10:04:59).

Minutes with no trades have no bar, so bars per day vary (1m: ADVANC 268-307, KBANK 225-307 · 5m: 62-64).
Weekdays with no data (market closed): 2026-07-28, 2026-07-29, 2026-08-12, 2026-10-13, 2026-10-16, 2026-10-23.

TradingView only serves about 5,000 bars per interval, so history is limited: 1m reaches back about 1 month and 5m about 4 months. Older bars drop off unless they are collected daily.

On the 18 days both files cover, the 5m bars match the 1m bars aggregated to 5 minutes exactly (open/high/low/close and volume, checked 2026-10-27).
