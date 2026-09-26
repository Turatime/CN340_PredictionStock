"""
task2_next_day_direction/models/model_factory.py
-------------------------------------------------------------------------
โมเดล Classification สำหรับ Task 2 (Next-Day Direction Up/Down):
1. ANN (MLPClassifier) - บังคับตามเกณฑ์วิชา CN340
2. Random Forest Classifier
3. Gradient Boosting Classifier (CatBoost / XGBoost)
4. Logistic Regression (L2 Regularized)
5. SVC (Support Vector Classifier, RBF Kernel)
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


def get_next_day_direction_models(ticker: str = "STOCK", random_state: int = 42) -> Dict[str, Any]:
    # 1. ANN (Multi-Layer Perceptron)
    ann_clf = MLPClassifier(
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

    # 2. Random Forest Classifier
    rf_clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=4,
        min_samples_split=8,
        min_samples_leaf=4,
        random_state=random_state,
        n_jobs=-1
    )

    # 3. Gradient Boosting
    if HAS_CATBOOST:
        boost_clf = CatBoostClassifier(
            iterations=300,
            depth=4,
            learning_rate=0.03,
            verbose=0,
            allow_writing_files=False,
            random_state=random_state
        )
    elif HAS_XGBOOST:
        boost_clf = XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.02,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        boost_clf = HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=3,
            learning_rate=0.02,
            random_state=random_state
        )

    # 4. Logistic Regression
    log_reg = LogisticRegression(C=0.5, penalty='l2', max_iter=1000, random_state=random_state)

    # 5. SVC
    svc_clf = SVC(kernel='rbf', C=1.0, probability=True, random_state=random_state)

    boost_key = 'CatBoost' if HAS_CATBOOST else ('XGBoost' if HAS_XGBOOST else 'HistGradientBoosting')

    return {
        'ANN': ann_clf,
        'RandomForest': rf_clf,
        boost_key: boost_clf,
        'LogisticRegression': log_reg,
        'SVM': svc_clf
    }
