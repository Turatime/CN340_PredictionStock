# Intraday data

Source: TradingView (SET, regular session, split-adjusted). Timezone: Asia/Bangkok (+07:00).

| File | Bars | Trading days | Frequency | Period |
|---|---|---|---|---|
| `ADVANC_1m.csv` | 5,338 | 18 | 1 minute | 2026-09-28 09:58 to 2026-10-26 16:38 |
| `KBANK_1m.csv` | 5,300 | 18 | 1 minute | 2026-09-28 09:58 to 2026-10-26 16:38 |

Columns: `datetime,open,high,low,close,volume`.

Minutes with no trades have no bar, so bars per day vary (ADVANC 268-307, KBANK 225-307).
No data on 2026-10-13, 2026-10-16 and 2026-10-23 (market closed).
