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
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    StackingClassifier, StackingRegressor
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, Ridge

# Import CatBoost
HAS_CATBOOST = False
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

# พยายาม Import XGBoost หากไม่มีในเครื่อง ให้ Fallback ไปใช้ HistGradientBoosting ของ Sklearn อัตโนมัติ
HAS_XGBOOST = False
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


def get_model_instances(ticker: str = "STOCK", random_state: int = 42) -> Dict[str, Dict[str, Any]]:
    """
    สร้างคอนฟิกและอินสแตนซ์ของโมเดลทั้ง 3 อัลกอริทึมหลัก + CatBoost + Stacking Ensemble
    รองรับ Stock-Specific Hyperparameter Tuning แยกตามสภาวะความผันผวนของ ADVANC และ KBANK
    """
    ticker_clean = str(ticker).upper().strip()

    if 'ADVANC' in ticker_clean:
        # 🟢 ADVANC (ความผันผวนต่ำ, Dividend/Defensive Stock):
        # เน้น Regularization ที่เข้มงวดเพื่อคุม Overfitting (ต้นไม้ตื้นขึ้น + L2 Weight Decay)
        xgb_reg_instance = XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.02,
            subsample=0.7, colsample_bytree=0.7, random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingRegressor(
            max_iter=200, max_depth=3, learning_rate=0.02, random_state=random_state
        )

        xgb_cls_dir = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.02,
            subsample=0.7, colsample_bytree=0.7, eval_metric='logloss',
            random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.02, random_state=random_state
        )

        cat_cls_dir = CatBoostClassifier(iterations=250, depth=4, learning_rate=0.03, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_cls_dir
        cat_reg_price = CatBoostRegressor(iterations=250, depth=4, learning_rate=0.03, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_reg_instance
        cat_cls_eo = CatBoostClassifier(iterations=150, depth=3, learning_rate=0.01, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_cls_dir

        rf_reg_instance = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_split=8, random_state=random_state, n_jobs=-1)
        rf_cls_dir_instance = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_split=8, random_state=random_state, n_jobs=-1)
        mlp_cls_dir_instance = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.01, learning_rate_init=0.001, max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=random_state)
        mlp_reg_instance = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=0.01, learning_rate_init=0.001, max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=random_state)
    elif 'KBANK' in ticker_clean:
        # 🟢 KBANK (ความผันผวนสูง, Cyclical Bank Stock):
        # ปรับต้นไม้ลึกขึ้นเล็กน้อย และเพิ่ม Learning Rate เพื่อรองรับการเปลี่ยนแปลงของสภาวะตลาด
        xgb_reg_instance = XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingRegressor(
            max_iter=300, max_depth=4, learning_rate=0.03, random_state=random_state
        )

        xgb_cls_dir = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, eval_metric='logloss',
            random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingClassifier(
            max_iter=300, max_depth=5, learning_rate=0.04, random_state=random_state
        )

        cat_cls_dir = CatBoostClassifier(iterations=250, depth=4, learning_rate=0.03, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_cls_dir
        cat_reg_price = CatBoostRegressor(iterations=250, depth=4, learning_rate=0.03, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_reg_instance
        cat_cls_eo = CatBoostClassifier(iterations=150, depth=3, learning_rate=0.01, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_cls_dir

        rf_reg_instance = RandomForestRegressor(n_estimators=250, max_depth=6, min_samples_split=5, random_state=random_state, n_jobs=-1)
        rf_cls_dir_instance = RandomForestClassifier(n_estimators=250, max_depth=7, min_samples_split=4, random_state=random_state, n_jobs=-1)
        mlp_cls_dir_instance = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.001, learning_rate_init=0.001, max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=random_state)
        mlp_reg_instance = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.001, learning_rate_init=0.001, max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=random_state)
    else:
        # General Default Configuration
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

        cat_cls_dir = CatBoostClassifier(iterations=250, depth=4, learning_rate=0.03, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_cls_dir
        cat_reg_price = CatBoostRegressor(iterations=250, depth=4, learning_rate=0.03, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_reg_instance
        cat_cls_eo = CatBoostClassifier(iterations=150, depth=3, learning_rate=0.01, verbose=0, allow_writing_files=False, random_state=random_state) if HAS_CATBOOST else xgb_cls_dir

        rf_reg_instance = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_split=5, random_state=random_state, n_jobs=-1)
        rf_cls_dir_instance = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_split=5, random_state=random_state, n_jobs=-1)
        mlp_cls_dir_instance = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.001, learning_rate_init=0.001, max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=random_state)
        mlp_reg_instance = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.001, learning_rate_init=0.001, max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=random_state)

    xgb_cls_eo = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.01,
        subsample=0.8, eval_metric='logloss', random_state=random_state, n_jobs=-1
    ) if HAS_XGBOOST else HistGradientBoostingClassifier(
        max_iter=100, max_depth=3, learning_rate=0.01, random_state=random_state
    )

    # 🌟 Stacking Ensemble (Meta-Learner Architecture)
    stacking_cls_dir = StackingClassifier(
        estimators=[
            ('rf', rf_cls_dir_instance),
            ('hgb', HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.03, random_state=random_state)),
            ('cat', cat_cls_dir)
        ],
        final_estimator=LogisticRegression(C=0.5, random_state=random_state)
    )

    models = {
        # Task 1: Y_Price (Exact Price Regression)
        'Y_Price': {
            'ANN': mlp_reg_instance,
            'XGBoost': xgb_reg_instance,
            'CatBoost': cat_reg_price,
            'RandomForest': rf_reg_instance,
            'SVM': SVR(kernel='rbf', C=1.0, epsilon=0.01),
            'LogisticRegression': Ridge(alpha=1.0, random_state=random_state)
        },

        # Task 2: Y_Direction (Up/Down Binary Classification)
        'Y_Direction': {
            'ANN': mlp_cls_dir_instance,
            'XGBoost': xgb_cls_dir,
            'CatBoost': cat_cls_dir,
            'StackingEnsemble': stacking_cls_dir,
            'RandomForest': rf_cls_dir_instance,
            'SVM': SVC(kernel='rbf', C=1.0, random_state=random_state),
            'LogisticRegression': LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)
        },

        # Task 3: Y_EvenOdd (Even/Odd Binary Classification)
        'Y_EvenOdd': {
            'ANN': MLPClassifier(
                hidden_layer_sizes=(16,),
                activation='relu',
                solver='adam',
                alpha=0.01,  # L2 Weight Decay
                max_iter=1000,
                random_state=random_state
            ),
            'XGBoost': xgb_cls_eo,
            'CatBoost': cat_cls_eo,
            'RandomForest': RandomForestClassifier(
                n_estimators=150,
                max_depth=3,  # ต้นไม้ตื้นเพื่อสู้กับ Noise
                min_samples_split=10,
                random_state=random_state,
                n_jobs=-1
            ),
            'SVM': SVC(kernel='rbf', C=0.5, random_state=random_state),
            'LogisticRegression': LogisticRegression(C=0.1, max_iter=1000, random_state=random_state)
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

