"""
model_tuning.py
-------------------------------------------------------------------------
Hyperparameter Tuning ร่วมกันของทั้ง 6 Tasks

- จูนบน Inner Validation ภายใน Train Window ของแต่ละ Fold เท่านั้น (ไม่แตะ Test)
- Search Space ของโมเดล Tree ถูกจำกัดความซับซ้อนทุกตัวเลือก (ต้นไม้ตื้น,
  ข้อมูลต่อ Leaf สูง, มี L2) เพื่อลด Overfitting ที่พบในโมเดล Tree
- Grid แยกตามชนิดของโมเดล (class name) จึงใช้ได้กับทุก Task และทุก Fallback
-------------------------------------------------------------------------
"""

from sklearn.base import clone

PARAM_GRIDS = {
    # --- Tree Ensembles (Regularized Search Space) ---
    "RandomForestClassifier": [
        {"max_depth": 3, "min_samples_leaf": 30, "max_features": "sqrt"},
        {"max_depth": 4, "min_samples_leaf": 20, "max_features": "sqrt"},
        {"max_depth": 5, "min_samples_leaf": 40, "max_features": 0.5},
    ],
    "RandomForestRegressor": [
        {"max_depth": 3, "min_samples_leaf": 30, "max_features": "sqrt"},
        {"max_depth": 4, "min_samples_leaf": 20, "max_features": "sqrt"},
        {"max_depth": 5, "min_samples_leaf": 40, "max_features": 0.5},
    ],
    "CatBoostClassifier": [
        {"depth": 2, "l2_leaf_reg": 10, "iterations": 200, "learning_rate": 0.03},
        {"depth": 3, "l2_leaf_reg": 10, "iterations": 200, "learning_rate": 0.03},
        {"depth": 3, "l2_leaf_reg": 30, "iterations": 150, "learning_rate": 0.05},
    ],
    "CatBoostRegressor": [
        {"depth": 2, "l2_leaf_reg": 10, "iterations": 200, "learning_rate": 0.03},
        {"depth": 3, "l2_leaf_reg": 10, "iterations": 200, "learning_rate": 0.03},
        {"depth": 3, "l2_leaf_reg": 30, "iterations": 150, "learning_rate": 0.05},
    ],
    "XGBClassifier": [
        {"max_depth": 2, "min_child_weight": 10, "reg_lambda": 10, "n_estimators": 200, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.7},
        {"max_depth": 3, "min_child_weight": 20, "reg_lambda": 10, "n_estimators": 150, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.7},
    ],
    "XGBRegressor": [
        {"max_depth": 2, "min_child_weight": 10, "reg_lambda": 10, "n_estimators": 200, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.7},
        {"max_depth": 3, "min_child_weight": 20, "reg_lambda": 10, "n_estimators": 150, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.7},
    ],
    "HistGradientBoostingClassifier": [
        {"max_depth": 2, "min_samples_leaf": 40, "l2_regularization": 1.0, "max_iter": 200, "learning_rate": 0.03},
        {"max_depth": 3, "min_samples_leaf": 30, "l2_regularization": 1.0, "max_iter": 150, "learning_rate": 0.03},
    ],
    "HistGradientBoostingRegressor": [
        {"max_depth": 2, "min_samples_leaf": 40, "l2_regularization": 1.0, "max_iter": 200, "learning_rate": 0.03},
        {"max_depth": 3, "min_samples_leaf": 30, "l2_regularization": 1.0, "max_iter": 150, "learning_rate": 0.03},
    ],
    # --- Linear / Kernel / Neural Models ---
    "LogisticRegression": [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}],
    "Ridge": [{"alpha": 1.0}, {"alpha": 10.0}, {"alpha": 100.0}],
    "SVC": [{"C": 0.3}, {"C": 1.0}, {"C": 3.0}],
    "SVR": [{"C": 0.3}, {"C": 1.0}, {"C": 3.0}],
    "MLPClassifier": [{"alpha": 0.1, "hidden_layer_sizes": (16,)}, {"alpha": 1.0, "hidden_layer_sizes": (32, 16)}],
    "MLPRegressor": [{"alpha": 0.1, "hidden_layer_sizes": (16,)}, {"alpha": 1.0, "hidden_layer_sizes": (32, 16)}],
}


def get_param_grid(model) -> list:
    """คืนรายการชุด Hyperparameter ของโมเดลนี้ (ตัดคีย์ที่โมเดลไม่รองรับออก); ไม่มี Grid = ใช้ค่าเดิม"""
    grid = PARAM_GRIDS.get(type(model).__name__)
    if not grid:
        return [{}]
    # CatBoost คืนค่าเฉพาะพารามิเตอร์ที่ตั้งไว้ใน get_params() จึงไม่กรอง (รองรับทุกคีย์ใน Grid อยู่แล้ว)
    if type(model).__name__.startswith("CatBoost"):
        return [dict(params) for params in grid]
    valid_keys = set(model.get_params().keys())
    return [{k: v for k, v in params.items() if k in valid_keys} for params in grid]


def tune_models(candidate_models: dict, fit_and_score, higher_is_better: bool = True):
    """
    จูนทุกโมเดลบน Inner Validation
    fit_and_score(name, model) -> คะแนนบน Inner Validation (ฟิตโมเดลภายในฟังก์ชัน)
    คืนค่า (best_params ต่อโมเดล, best_score ต่อโมเดล)
    """
    best_params, best_scores = {}, {}
    for name, base_model in candidate_models.items():
        for params in get_param_grid(base_model):
            model = clone(base_model).set_params(**params)
            score = fit_and_score(name, model)
            is_better = name not in best_scores or (score > best_scores[name] if higher_is_better else score < best_scores[name])
            if is_better:
                best_params[name] = params
                best_scores[name] = score
    return best_params, best_scores


def apply_best_params(models: dict, best_params: dict) -> dict:
    """ตั้งค่า Hyperparameter ที่ดีที่สุดให้โมเดลชุดใหม่ (ใช้ตอน Retrain บน Full Train Window)"""
    for name, model in models.items():
        if best_params.get(name):
            model.set_params(**best_params[name])
    return models
