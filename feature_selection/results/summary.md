# Feature Selection Summary (Fold 1 Train 2021-2023, Min Mean Validation Loss)

| Task | หุ้น | Metric | Candidate | หลัง Phase A | เลือกได้ | Loss (หลัง Phase A) | Loss (ที่เลือก) | ฟีเจอร์ที่เลือก |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| task1_price | ADVANC | Return MAE | 20 | 15 | **2** | 0.0071 | 0.0069 | `Volat_20D`, `Overnight_Gap` |
| task1_price | KBANK | Return MAE | 20 | 12 | **2** | 0.0077 | 0.0076 | `Volat_20D`, `Overnight_Gap` |
| task2_direction | ADVANC | Log-Loss | 15 | 12 | **7** | 0.6192 | 0.6137 | `RSI_14`, `MACD_Hist`, `Price_Velocity`, `Upper_Shadow`, `Overnight_Gap`, `ROC_1D`, `Lag1_Return` |
| task2_direction | KBANK | Log-Loss | 16 | 14 | **5** | 0.6270 | 0.6230 | `RSI_14`, `MACD_Hist`, `Overnight_Gap`, `Norm_Intraday_Range`, `Garman_Klass_Vol` |
| task3_evenodd | ADVANC | Log-Loss | 14 | 13 | **5** | 0.7002 | 0.6842 | `Upper_Shadow`, `Adj_Overnight_Gap`, `Price_Velocity`, `BB_Bandwidth`, `Is_Dividend_Season` |
| task3_evenodd | KBANK | Log-Loss | 13 | 12 | **4** | 0.7012 | 0.6865 | `Spread_VWAP`, `Vol_Ratio_5D`, `Adj_Overnight_Gap`, `Reversal_Pressure` |
| task1_next_day_price | ADVANC | Return MAE | 32 | 25 | **7** | 0.0079 | 0.0074 | `Overnight_Gap`, `Lag1_Return`, `Upper_Shadow`, `MACD_Hist`, `Vol_Ratio_5D`, `Is_Dividend_Season`, `Is_Month_End` |
| task1_next_day_price | KBANK | Return MAE | 32 | 26 | **2** | 0.0095 | 0.0089 | `Overnight_Gap`, `Price_Velocity` |
| task2_next_day_direction | ADVANC | Log-Loss | 32 | 25 | **12** | 0.6958 | 0.6674 | `Overnight_Gap`, `Lag1_Return`, `Lag3_Return`, `Price_Velocity`, `BB_Bandwidth`, `Volat_5D`, `Volat_20D`, `RSI_14`, `MACD_Hist`, `Vol_Ratio_5D`, `Is_Friday`, `Is_Month_End` |
| task2_next_day_direction | KBANK | Log-Loss | 32 | 26 | **7** | 0.7134 | 0.6906 | `ROC_5D`, `Overnight_Gap`, `Lag2_Return`, `BB_PercentB`, `Upper_Shadow`, `RSI_14`, `MACD_Hist` |
| task3_next_day_evenodd | ADVANC | Log-Loss | 21 | 19 | **5** | 0.7043 | 0.6841 | `Lag1_EvenOdd`, `Lag2_EvenOdd`, `Lag3_EvenOdd`, `Rolling_Even_Ratio_5D`, `Lower_Shadow` |
| task3_next_day_evenodd | KBANK | Log-Loss | 21 | 21 | **7** | 0.7308 | 0.6873 | `Price_Fractional`, `Tick_Spread`, `Lower_Shadow`, `Vol_Ratio_5D`, `Day_of_Week`, `Is_Friday`, `Is_Month_End` |
