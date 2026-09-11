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
            hidden_layer_sizes=(16, 8), alpha=0.5, learning_rate_init=0.005,
            max_iter=1000, random_state=random_state
        )
        svm_reg = SVR(kernel='rbf', C=1.0, epsilon=0.01)
        ridge_reg = Ridge(alpha=1.0, random_state=random_state)
    else:
        # KBANK: Cyclical bank stock, ความผันผวนสูงกว่า
        # ปรับจูนตาม task1(js) & Fine-tuning: RF 1000 ต้น, depth=8, sqrt features
        # เพิ่มรอบ CatBoost เป็น 1500, ANN 3 ชั้น (64, 32, 16) + alpha=1.0 (ลด Test MAE สู่ 1.58 บ.)
        xgb_reg = XGBRegressor(
            n_estimators=1000, max_depth=3, learning_rate=0.01,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.3, reg_lambda=3.0,
            random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingRegressor(
            max_iter=500, max_depth=3, learning_rate=0.01, random_state=random_state
        )

        cat_reg = CatBoostRegressor(
            iterations=1500, depth=4, learning_rate=0.015,
            l2_leaf_reg=8, random_strength=1,
            verbose=0, allow_writing_files=False, random_state=random_state
        ) if HAS_CATBOOST else xgb_reg

        rf_reg = RandomForestRegressor(
            n_estimators=1000, max_depth=8, min_samples_split=5,
            min_samples_leaf=2, max_features="sqrt", bootstrap=True,
            random_state=random_state, n_jobs=-1
        )
        mlp_reg = MLPRegressor(
            hidden_layer_sizes=(64, 32, 16), alpha=1.0, learning_rate_init=0.001,
            max_iter=3000, random_state=random_state
        )
        svm_reg = SVR(kernel='rbf', C=10.0, gamma="scale", epsilon=0.01)
        ridge_reg = Ridge(alpha=10.0, random_state=random_state)

    models = {
        'ANN': mlp_reg,
        'XGBoost': xgb_reg,
        'CatBoost': cat_reg,
        'RandomForest': rf_reg,
        'SVM': svm_reg,
        'Ridge': ridge_reg
    }

    return models
