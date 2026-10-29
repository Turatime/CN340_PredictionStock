"""Settings for Task 1 (session close): two forecasts per trading day for ADVANC.

Round "morning": after the close of day d, forecast the morning-session close (last
trade before 12:30) of the next trading day. Must be sent before 09:30.
Round "afternoon": after the morning session of day d, forecast the official close
of day d. Must be sent before 13:00.
"""
from pathlib import Path

TICKER = "ADVANC"
TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = TASK_DIR / "results"
TZ = "Asia/Bangkok"

ROUNDS = ("morning", "afternoon")
MORNING_END = "12:30"      # bars starting before this belong to the morning session
DAY_CLOSE_CUT = "16:30"    # "price at the Thai close" for world markets
# The morning round is sent before 09:30. World prices are read from bars that ended by
# 09:00, leaving room for the 15-minute delay of free data and the run itself.
MORNING_CUTOFF = "09:00"
AFTERNOON_CUTOFF = "12:30"

INTERVALS = ("1m", "5m", "15m", "30m", "1h")
MARKET = "SET50"                        # data/SET50_1h.csv
WORLD = {"spx": "SPX", "nk": "NI225", "hsi": "HSI"}  # data/<name>_1h.csv
# Sources of the "extra" feature group: E-mini S&P 500 futures (trade through the Asian
# day), USD/THB, and SET50 index futures on TFEX (trade until 16:55, after the spot close).
EXTRA = {"es": "ES1", "thb": "USDTHB", "fut": "S501"}  # data/<name>_1h.csv
DIVIDENDS = DATA_DIR / "dividends.csv"

# The last 60 trading days (about 3 months) are test, the 60 before are val, the rest train.
N_TEST_DAYS = 60
N_VAL_DAYS = 60
CV_FOLDS = 3
RANDOM_STATE = 0
TARGET_SCALE = 1e4  # models learn the return from the base price in basis points

# Rounds where the live run sends naive even though a model was fitted. Morning: across
# 15m/30m/1h and every feature group (results/compare/COMPARE.md), no model beat naive on
# test, and every morning model overfits (check O1). Naive = yesterday's close.
SEND_NAIVE = {}  # morning was naive until ticks.py (see LIVE_METHOD)

# What the live run sends. The competition scores RMSE over every forecast of both rounds.
# Both rounds forecast the move in SET price steps (ticks.py): classifiers give the
# probability of -3..+3 steps from the base price, the answer is the whole number of
# steps nearest the expected move (a tie goes toward the base). No price is rounded.
# Morning: RandomForest (1h, base+detail). Afternoon: HistGB (30m), best step method on val.
# Both rounds together: val 0.983 of naive RMSE (DM p 0.048), test 0.980 (2.345 vs 2.393).
LIVE_METHOD = {"morning": {"kind": "steps", "models": ["RandomForest"], "answer": "mean"},
               "afternoon": {"kind": "steps", "models": ["HistGB"], "answer": "mean"}}

# Settings that replace results/compare/pick.json. Afternoon: with the Premium 5m data
# (322 days) study B picks 5m by 0.003 baht of val RMSE, a tie with 30m. On the 120
# walk-forward val days of improve.py 30m is better in every variant (ensemble +
# volscale 0.970 vs 0.975 of naive), so 30m stays.
PICK_OVERRIDE = {"afternoon": {"interval": "30m", "groups": ["base", "detail", "market", "world"],
                               "reason": "5m and 30m tie on study B val; 30m better on 120 walk-forward val days"}}

# The live run sends the forecast rounded to the SET price step (ADVANC 200-400 baht:
# 1 baht), since a real price is always on the step. For squared error the best price on
# the grid is the step nearest the forecast. Afternoon, walk-forward: val RMSE 2.707 ->
# 2.696 rounded (chosen on val); test 1.516 -> 1.538, still below naive 1.623.
ROUND_TO_TICK = False  # replaced by the step forecasts of LIVE_METHOD
