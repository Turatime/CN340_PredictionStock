"""
task1_price/models/model_factory.py
-------------------------------------------------------------------------
นิยามและสร้างโมเดล Regression สำหรับ Task 1: Y_Price (Exact Price Prediction)
รองรับทั้ง ADVANC และ KBANK ตามเกณฑ์วิชา CN340
-------------------------------------------------------------------------
"""

from typing import Dict, Any
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge

# CatBoost
HAS_CATBOOST = False
try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

# XGBoost
HAS_XGBOOST = False
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


def get_task1_models(ticker: str = "STOCK", random_state: int = 42) -> Dict[str, Any]:
    """
    คืนค่า Dict ของโมเดล Regression ทั้งหมดสำหรับ Task 1
    ปรับแต่ง Hyperparameters ให้เหมาะกับหุ้นแต่ละตัว (ADVANC vs KBANK)
    """
    ticker_clean = str(ticker).upper().strip()

    if 'ADVANC' in ticker_clean:
        # ADVANC: Defensive stock, คุม Overfitting ด้วยต้นไม้ตื้น + L2 Regularization
        xgb_reg = XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.02,
            subsample=0.7, colsample_bytree=0.7, random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingRegressor(
            max_iter=200, max_depth=3, learning_rate=0.02, random_state=random_state
        )

        cat_reg = CatBoostRegressor(
            iterations=250, depth=4, learning_rate=0.03,
            verbose=0, allow_writing_files=False, random_state=random_state
        ) if HAS_CATBOOST else xgb_reg

        rf_reg = RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_split=8,
            random_state=random_state, n_jobs=-1
        )
        mlp_reg = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=0.01, learning_rate_init=0.001,
            max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=random_state
        )
    else:
        # KBANK: Cyclical bank stock, ความผันผวนสูงกว่า
        xgb_reg = XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingRegressor(
            max_iter=300, max_depth=4, learning_rate=0.03, random_state=random_state
        )

        cat_reg = CatBoostRegressor(
            iterations=250, depth=4, learning_rate=0.03,
            verbose=0, allow_writing_files=False, random_state=random_state
        ) if HAS_CATBOOST else xgb_reg

        rf_reg = RandomForestRegressor(
            n_estimators=250, max_depth=6, min_samples_split=5,
            random_state=random_state, n_jobs=-1
        )
        mlp_reg = MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=0.001, learning_rate_init=0.001,
            max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=random_state
        )

    models = {
        'ANN': mlp_reg,
        'XGBoost': xgb_reg,
        'CatBoost': cat_reg,
        'RandomForest': rf_reg,
        'SVM': SVR(kernel='rbf', C=1.0, epsilon=0.01),
        'Ridge': Ridge(alpha=1.0, random_state=random_state)
    }

    return models
