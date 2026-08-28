"""
src/models.py
-------------------------------------------------------------------------
โมดูลนิยามและสร้างโมเดล Machine Learning 3 อัลกอริทึม:
1. ANN (Artificial Neural Network / MLP) - โมเดลบังคับ
2. XGBoost / Gradient Boosting (Gradient Boosted Decision Trees)
3. Random Forest (Ensemble Trees)

ออกแบบแยกตามโจทย์ 3 แบบ:
- Task 1: Regression (Y_Price)
- Task 2: Classification 1 (Y_Direction - Up/Down)
- Task 3: Classification 2 (Y_EvenOdd - Even/Odd)
-------------------------------------------------------------------------
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor
)
from sklearn.neural_network import MLPClassifier, MLPRegressor

# พยายาม Import XGBoost หากไม่มีในเครื่อง ให้ Fallback ไปใช้ HistGradientBoosting ของ Sklearn อัตโนมัติ
HAS_XGBOOST = False
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def get_model_instances(random_state: int = 42) -> Dict[str, Dict[str, Any]]:
    """
    สร้างคอนฟิกและอินสแตนซ์ของโมเดลทั้ง 3 อัลกอริทึม สำหรับทั้ง 3 โจทย์
    """
    xgb_reg_instance = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1
    ) if HAS_XGBOOST else HistGradientBoostingRegressor(
        max_iter=300, max_depth=4, learning_rate=0.03, random_state=random_state
    )

    xgb_cls_dir = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, eval_metric='logloss',
        random_state=random_state, n_jobs=-1
    ) if HAS_XGBOOST else HistGradientBoostingClassifier(
        max_iter=300, max_depth=4, learning_rate=0.03, random_state=random_state
    )

    xgb_cls_eo = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.01,
        subsample=0.8, eval_metric='logloss', random_state=random_state, n_jobs=-1
    ) if HAS_XGBOOST else HistGradientBoostingClassifier(
        max_iter=100, max_depth=3, learning_rate=0.01, random_state=random_state
    )

    models = {
        # Task 1: Y_Price (Exact Price Regression)
        'Y_Price': {
            'ANN': MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation='relu',
                solver='adam',
                learning_rate_init=0.001,
                max_iter=400,
                early_stopping=True,
                n_iter_no_change=15,
                random_state=random_state
            ),
            'XGBoost': xgb_reg_instance,
            'RandomForest': RandomForestRegressor(
                n_estimators=200,
                max_depth=6,
                min_samples_split=5,
                random_state=random_state,
                n_jobs=-1
            )
        },

        # Task 2: Y_Direction (Up/Down Binary Classification)
        'Y_Direction': {
            'ANN': MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation='relu',
                solver='adam',
                learning_rate_init=0.001,
                max_iter=400,
                early_stopping=True,
                n_iter_no_change=15,
                random_state=random_state
            ),
            'XGBoost': xgb_cls_dir,
            'RandomForest': RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_split=5,
                random_state=random_state,
                n_jobs=-1
            )
        },

        # Task 3: Y_EvenOdd (Even/Odd Binary Classification)
        'Y_EvenOdd': {
            'ANN': MLPClassifier(
                hidden_layer_sizes=(16,),
                activation='relu',
                solver='adam',
                alpha=0.01,  # L2 Weight Decay
                max_iter=300,
                random_state=random_state
            ),
            'XGBoost': xgb_cls_eo,
            'RandomForest': RandomForestClassifier(
                n_estimators=150,
                max_depth=3,  # ต้นไม้ตื้นเพื่อสู้กับ Noise
                min_samples_split=10,
                random_state=random_state,
                n_jobs=-1
            )
        }
    }

    return models


def prepare_scaled_features(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    เตรียม Feature Scaling (StandardScaler) สำหรับโมเดล ANN โดยเฉพาะ
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler
