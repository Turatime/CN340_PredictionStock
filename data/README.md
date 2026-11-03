# Intraday data

Source: TradingView (SET, regular session, split-adjusted). Timezone: Asia/Bangkok (+07:00).

| File | Bars | Trading days | Period | Bars per day |
|---|---|---|---|---|
| `ADVANC_1m.csv` | 20,097 | 67 | 2026-07-20 09:55 to 2026-10-28 16:36 | 268-309 |
| `KBANK_1m.csv` | 21,000 | 72 | 2026-07-13 09:59 to 2026-10-28 16:36 | 225-309 |
| `ADVANC_5m.csv` | 20,264 | 322 | 2025-06-30 09:55 to 2026-10-28 16:35 | 58-64 |
| `KBANK_5m.csv` | 20,259 | 322 | 2025-06-30 09:55 to 2026-10-28 16:35 | 59-64 |
| `ADVANC_15m.csv` | 20,258 | 906 | 2023-02-01 09:55 to 2026-10-28 16:30 | 13-23 |
| `KBANK_15m.csv` | 20,259 | 906 | 2023-02-01 09:55 to 2026-10-28 16:30 | 13-23 |
| `ADVANC_30m.csv` | 20,338 | 1,652 | 2020-01-02 09:55 to 2026-10-28 16:30 | 8-13 |
| `KBANK_30m.csv` | 20,328 | 1,652 | 2020-01-02 09:55 to 2026-10-28 16:30 | 8-13 |
| `ADVANC_1h.csv` | 20,650 | 2,871 | 2015-01-05 09:55 to 2026-10-28 16:00 | 6-8 |
| `KBANK_1h.csv` | 20,659 | 2,871 | 2015-01-05 09:55 to 2026-10-28 16:00 | 6-8 |

Columns: `datetime,open,high,low,close,volume`. The timestamp is the bar's start time (a 5-minute bar at 10:00 covers 10:00:00-10:04:59).

Minutes with no trades have no bar, so bars per day vary. SET holidays have no bars.

The files were pulled on 2026-10-29 with a TradingView Premium account, which serves about 20,000 bars per interval (a free account serves about 5,000). With Premium, 1m reaches back about 3 months, 5m about 16 months, 15m to 2023, 30m to 2020 and 1h to 2015. Bars of 2026-10-29 (session still open) were left out. `scripts/fetch_intraday.py` uses the free feed and merges new bars into these files, so run it every trading day to keep the older bars.

Checks (2026-10-29): every bar already in the files before the Premium pull was identical to the Premium bar at the same timestamp; on the days both files cover, the 5m bars match the 1m bars aggregated to 5 minutes exactly (open/high/low/close and volume), for both ADVANC and KBANK.

ADVANC_15m, ADVANC_30m and ADVANC_1h are the Premium files plus the 2026-10-29 bars that the live fetch had already added (23, 13 and 8 bars), so they end on 2026-10-29. Two ADVANC_30m bars (2026-08-31 12:00 and 2026-09-04 15:30) differ from the earlier free-feed copy in volume only; the Premium values are kept. Task 1 results on this branch were computed on the shorter ADVANC files and need a rerun to match.
