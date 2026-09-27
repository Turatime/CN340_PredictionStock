"""
task3_evenodd/models/model_factory.py
-------------------------------------------------------------------------
นิยามและสร้างโมเดล Classification สำหรับ Task 3: Y_EvenOdd (Even/Odd Prediction)
ออกแบบเพื่อสู้กับ Microstructure Noise (เน้น Regularization และโมเดลตื้น)
-------------------------------------------------------------------------
"""

from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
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


def get_task3_models(ticker: str = "STOCK", random_state: int = 42) -> Dict[str, Any]:
    """
    คืนค่า Dict ของโมเดล Binary Classification สำหรับ Task 3 (Even/Odd)
    คุม Overfitting อย่างเข้มงวดเพื่อรับมือกับ Call Market Noise
    """
    xgb_cls = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.01,
        subsample=0.8, eval_metric='logloss', random_state=random_state, n_jobs=-1
    ) if HAS_XGBOOST else HistGradientBoostingClassifier(
        max_iter=100, max_depth=3, learning_rate=0.01, random_state=random_state
    )

    cat_cls = CatBoostClassifier(
        iterations=150, depth=3, learning_rate=0.01,
        verbose=0, allow_writing_files=False, random_state=random_state
    ) if HAS_CATBOOST else xgb_cls

    rf_cls = RandomForestClassifier(
        n_estimators=150,
        max_depth=3,
        min_samples_split=10,
        random_state=random_state,
        n_jobs=-1
    )

    mlp_cls = MLPClassifier(
        hidden_layer_sizes=(16,),
        activation='relu',
        solver='adam',
        alpha=0.01,
        max_iter=1000,
        random_state=random_state
    )

    ticker_clean = str(ticker).upper().strip()
    svm_c = 1.5 if 'ADVANC' in ticker_clean else 1.0

    models = {
        'ANN': mlp_cls,
        'XGBoost': xgb_cls,
        'CatBoost': cat_cls,
        'RandomForest': rf_cls,
        'SVM': SVC(kernel='rbf', C=svm_c, gamma='scale', random_state=random_state),  # ไม่ใช้ probability=True: Platt scaling ขัดกับ predict() และ run.py ใช้ sigmoid(decision_function) แทนอยู่แล้ว
        'LogisticRegression': LogisticRegression(C=0.01, max_iter=1000, random_state=random_state)
    }

    return models
