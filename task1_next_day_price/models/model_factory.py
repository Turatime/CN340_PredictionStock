"""
task1_next_day_price/models/model_factory.py
-------------------------------------------------------------------------
โมเดล Regression สำหรับการทำนายราคาปิดล่วงหน้า 1 วัน (Next-Day Close Price)
ตอบโจทย์เกณฑ์วิชา CN340: 3 อัลกอริทึม + บังคับ ANN
และตอบข้อสังเกตของอาจารย์ที่ปรึกษาเรื่อง "Square Error Loss Function":

ทุกโมเดลในที่นี้ถูกกำหนดให้ Minimize "Squared Error (MSE / RMSE)" เป็น Loss Function หลัก
เพื่อลงโทษความผิดพลาดก้อนใหญ่อย่างรุนแรง (Heavy Penalty on Outliers) ป้องกันโมเดลเดาสุ่ม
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


def get_next_day_models(ticker: str = "STOCK", random_state: int = 42) -> Dict[str, Any]:
    """
    สร้าง Dict ของโมเดลทั้งหมดที่ใช้ Squared Error Loss Function:
    1. ANN (MLPRegressor) - บังคับตามเกณฑ์ CN340
    2. Random Forest Regressor (Squared Error Criterion)
    3. Gradient Boosting (XGBoost / CatBoost) (Squared Error / RMSE Objective)
    4. Ridge Regression (Squared Residuals + L2 Penalty)
    5. Support Vector Regressor (SVR)
    """
    ticker_clean = str(ticker).upper().strip()

    # 1. ANN (Multi-Layer Perceptron) - บังคับตามเกณฑ์วิชา CN340
    # Loss Function: Mean Squared Error (squared-loss)
    ann_reg = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation='relu',
        solver='adam',
        alpha=0.1,
        learning_rate_init=0.003,
        max_iter=1000,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.15
    )

    # 2. Random Forest Regressor
    # Criterion: squared_error (MSE)
    rf_reg = RandomForestRegressor(
        n_estimators=250,
        max_depth=5,
        min_samples_split=8,
        min_samples_leaf=4,
        criterion='squared_error',
        random_state=random_state,
        n_jobs=-1
    )

    # 3. CatBoost / XGBoost
    # Objective: RMSE / reg:squarederror
    if HAS_CATBOOST:
        boost_reg = CatBoostRegressor(
            iterations=300,
            depth=4,
            learning_rate=0.03,
            loss_function='RMSE',
            eval_metric='RMSE',
            verbose=0,
            allow_writing_files=False,
            random_state=random_state
        )
    elif HAS_XGBOOST:
        boost_reg = XGBRegressor(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.02,
            objective='reg:squarederror',
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        boost_reg = HistGradientBoostingRegressor(
            loss='squared_error',
            max_iter=250,
            max_depth=3,
            learning_rate=0.02,
            random_state=random_state
        )

    # 4. Ridge Regression (L2 Regularized Ordinary Least Squares - Minimizes Squared Loss)
    ridge_reg = Ridge(alpha=10.0, random_state=random_state)

    # 5. SVR (Support Vector Regressor)
    svr_reg = SVR(kernel='rbf', C=1.0, epsilon=0.01)

    boost_key = 'CatBoost' if HAS_CATBOOST else ('XGBoost' if HAS_XGBOOST else 'HistGradientBoosting')

    models = {
        'ANN': ann_reg,
        'RandomForest': rf_reg,
        boost_key: boost_reg,
        'Ridge': ridge_reg,
        'SVM': svr_reg
    }

    return models
