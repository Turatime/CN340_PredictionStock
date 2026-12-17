# Market & Intraday Data

Source: TradingView (regular sessions, split-adjusted). Timezone: `Asia/Bangkok` (+07:00).
Columns in all price CSVs: `datetime,open,high,low,close,volume`. Each `datetime` is the bar's **start time** (for example, a 5-minute bar at `10:00` covers `10:00:00–10:04:59`; the `12:25` bar closes the morning session at `12:30`, and the `16:35` bar is the closing auction).

Minutes with no trades have no bar, so bars per day vary. SET holidays have no bars.

## Target stocks (ADVANC, KBANK)

| File | Bars | Trading days | Period (Bangkok time) | Bars / day | Updated by `predict_all.py` |
|---|---:|---:|---|---|---|
| `ADVANC_5m.csv` | 22,154 | 352 | `2025-06-30 09:55` to `2026-12-11 16:35` | 58–64 | yes |
| `KBANK_5m.csv` | 22,148 | 352 | `2025-06-30 09:55` to `2026-12-11 16:35` | 59–64 | yes |
| `ADVANC_15m.csv` | 20,948 | 936 | `2023-02-01 09:55` to `2026-12-11 16:30` | 13–23 | yes |
| `KBANK_15m.csv` | 20,949 | 936 | `2023-02-01 09:55` to `2026-12-11 16:30` | 13–23 | yes |
| `ADVANC_1h.csv` | 20,890 | 2,901 | `2015-01-05 09:55` to `2026-12-11 16:00` | 6–8 | yes |
| `KBANK_1h.csv` | 20,899 | 2,901 | `2015-01-05 09:55` to `2026-12-11 16:00` | 6–8 | yes |
| `ADVANC_1m.csv` | 20,097 | 67 | `2026-07-20 09:55` to `2026-10-28 16:36` | 268–309 | no (archive) |
| `KBANK_1m.csv` | 21,000 | 72 | `2026-07-13 09:59` to `2026-10-28 16:36` | 225–309 | no (archive) |
| `ADVANC_30m.csv` | 20,351 | 1,653 | `2020-01-02 09:55` to `2026-10-29 16:30` | 8–13 | no (archive) |
| `KBANK_30m.csv` | 20,328 | 1,652 | `2020-01-02 09:55` to `2026-10-28 16:30` | 8–13 | no (archive) |

## SET / Sector indices & Futures

| File | Symbol | Bars | Trading days | Period (Bangkok time) | Updated by `predict_all.py` |
|---|---|---:|---:|---|---|
| `SET50_1h.csv` | `SET:SET50` | 5,601 | 712 | `2024-01-02 09:55` to `2026-12-11 16:00` | yes |
| `ICT_1h.csv` | `SET:ICT` | 5,620 | 714 | `2024-01-02 09:55` to `2026-12-11 16:00` | yes |
| `BANK_1h.csv` | `SET:BANK` | 5,598 | 712 | `2024-01-02 09:55` to `2026-12-11 16:00` | yes |
| `S501_1h.csv` | `TFEX:S501!` | 6,696 | 957 | `2023-01-03 09:45` to `2026-12-11 16:45` | yes |
| `BANK_15m.csv` | `SET:BANK` | 5,228 | 228 | `2025-12-01 09:55` to `2026-11-11 16:30` | no (archive) |
| `ICT_15m.csv` | `SET:ICT` | 5,226 | 228 | `2025-12-01 09:55` to `2026-11-11 16:30` | no (archive) |
| `SET50_30m.csv` | `SET:SET50` | 5,660 | 438 | `2025-01-02 09:55` to `2026-10-28 16:30` | no (archive) |
| `S501_30m.csv` | `TFEX:S501!` | 5,714 | 440 | `2025-01-02 09:45` to `2026-10-28 16:45` | no (archive) |

## World markets & FX (Task 1 overnight / intraday features)

| File | Symbol | Bars | Trading days | Period (Bangkok time) | Updated by `predict_all.py` |
|---|---|---:|---:|---|---|
| `SPX_1h.csv` | `SP:SPX` | 6,904 | 1,206 | `2023-01-03 21:30` to `2026-12-12 03:30` | yes |
| `NI225_1h.csv` | `TVC:NI225` | 6,741 | 963 | `2023-01-04 07:00` to `2026-12-11 13:00` | yes |
| `HSI_1h.csv` | `TVC:HSI` | 5,789 | 969 | `2023-01-03 08:30` to `2026-12-11 14:00` | yes |
| `ES1_1h.csv` | `CME_MINI:ES1!` | 11,500 | 604 | `2025-01-02 06:00` to `2026-12-12 04:00` | yes |
| `USDTHB_1h.csv` | `FX_IDC:USDTHB` | 11,919 | 604 | `2025-01-01 05:00` to `2026-12-12 04:00` | yes |

## Dividends (`dividends.csv`)

Contains 6 ex-dividend (XD) dates for **ADVANC** from `2024-02-19` to `2026-08-19` (source: `stockanalysis.com/quote/bkk/ADVANC/dividend`). Used by Task 1 to back-adjust historical ADVANC prices and adjust the morning base price on an XD day. KBANK XD dates are intentionally omitted (documented in root `README.md`).

## Collection & Integrity Notes

- Base history up to `2026-10-28` was pulled on `2026-10-29` using a TradingView Premium account (~20,000 bars per interval, reaching back to 2015 on 1h and 2025-06-30 on 5m).
- Subsequent bars are fetched and merged incrementally by `scripts/fetch_intraday.py` (called automatically by `predict_all.py`) using TradingView's public chart feed (~5,000 bars window, 15-minute delay). Forming bars are dropped via `--drop-forming 15` so incomplete bars are never written.
- Integrity check (`2026-10-29`): overlapping bars matched the earlier feed identically, and `5m` bars matched `1m` bars aggregated to 5 minutes (OHLCV) for both ADVANC and KBANK.
