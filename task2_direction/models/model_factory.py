"""
task2_direction/models/model_factory.py
-------------------------------------------------------------------------
นิยามและสร้างโมเดล Classification สำหรับ Task 2: Y_Direction (Up/Down Prediction)
รองรับทั้ง ADVANC และ KBANK ตามเกณฑ์วิชา CN340
-------------------------------------------------------------------------
"""

from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

# CatBoost
HAS_CATBOOST = False
try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

# XGBoost
HAS_XGBOOST = False
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


def get_task2_models(ticker: str = "STOCK", random_state: int = 42) -> Dict[str, Any]:
    """
    คืนค่า Dict ของโมเดล Binary Classification สำหรับ Task 2
    ปรับแต่ง Hyperparameters ให้เหมาะกับสภาวะตลาดของ ADVANC vs KBANK
    """
    ticker_clean = str(ticker).upper().strip()

    if 'ADVANC' in ticker_clean:
        # ADVANC: ความผันผวนต่ำ, เน้นป้องกัน Overfitting
        xgb_cls = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.02,
            subsample=0.7, colsample_bytree=0.7, eval_metric='logloss',
            random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.02, random_state=random_state
        )

        cat_cls = CatBoostClassifier(
            iterations=250, depth=4, learning_rate=0.03,
            verbose=0, allow_writing_files=False, random_state=random_state
        ) if HAS_CATBOOST else xgb_cls

        rf_cls = RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_split=4, min_samples_leaf=1,
            max_features="sqrt", random_state=random_state, n_jobs=-1
        )
        mlp_cls = MLPClassifier(
            hidden_layer_sizes=(16, 8), alpha=0.5, learning_rate_init=0.002,
            max_iter=800, random_state=random_state
        )
    else:
        # KBANK: ความผันผวนสูง
        xgb_cls = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, eval_metric='logloss',
            random_state=random_state, n_jobs=-1
        ) if HAS_XGBOOST else HistGradientBoostingClassifier(
            max_iter=300, max_depth=5, learning_rate=0.04, random_state=random_state
        )

        cat_cls = CatBoostClassifier(
            iterations=250, depth=4, learning_rate=0.03,
            verbose=0, allow_writing_files=False, random_state=random_state
        ) if HAS_CATBOOST else xgb_cls

        rf_cls = RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_split=2, min_samples_leaf=2,
            max_features="sqrt", random_state=random_state, n_jobs=-1
        )
        mlp_cls = MLPClassifier(
            hidden_layer_sizes=(16, 8), alpha=0.5, learning_rate_init=0.002,
            max_iter=800, random_state=random_state
        )

    # Stacking Ensemble
    stacking_cls = StackingClassifier(
        estimators=[
            ('rf', rf_cls),
            ('hgb', HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.03, random_state=random_state)),
            ('cat', cat_cls)
        ],
        final_estimator=LogisticRegression(C=0.5, random_state=random_state)
    )

    models = {
        'ANN': mlp_cls,
        'XGBoost': xgb_cls,
        'CatBoost': cat_cls,
        'StackingEnsemble': stacking_cls,
        'RandomForest': rf_cls,
        'SVM': SVC(kernel='rbf', C=1.0, probability=True, random_state=random_state),
        'LogisticRegression': LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)
    }

    return models
