"""
task3_next_day_evenodd/models/model_factory.py
-------------------------------------------------------------------------
โมเดล Classification สำหรับ Task 3 (Next-Day Even/Odd Parity):
1. ANN (MLPClassifier) - บังคับตามเกณฑ์วิชา CN340
2. Random Forest Classifier
3. Gradient Boosting Classifier (CatBoost / XGBoost)
4. Logistic Regression
5. SVC (Support Vector Classifier)
-------------------------------------------------------------------------
"""

from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

HAS_CATBOOST = False
try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

HAS_XGBOOST = False
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


def get_next_day_evenodd_models(ticker: str = "STOCK", random_state: int = 42) -> Dict[str, Any]:
    ann_clf = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation='relu',
        solver='adam',
        alpha=0.5,
        learning_rate_init=0.003,
        max_iter=1000,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.15
    )

    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=3,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1
    )

    log_reg = LogisticRegression(C=0.1, penalty='l2', max_iter=1000, random_state=random_state)
    svc_clf = SVC(kernel='rbf', C=0.5, probability=True, random_state=random_state)

    models = {
        'ANN': ann_clf,
        'RandomForest': rf_clf,
        'LogisticRegression': log_reg,
        'SVM': svc_clf
    }

    if HAS_CATBOOST:
        models['CatBoost'] = CatBoostClassifier(
            iterations=200,
            depth=3,
            learning_rate=0.03,
            verbose=0,
            allow_writing_files=False,
            random_state=random_state
        )
    elif HAS_XGBOOST:
        models['XGBoost'] = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.02,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        models['HistGradientBoosting'] = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=3,
            learning_rate=0.02,
            random_state=random_state
        )

    return models
