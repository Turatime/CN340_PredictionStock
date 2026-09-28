"""
Feature selection: rank features by mutual information (computed on TRAIN
only), then sweep how many of the top-ranked features to keep, scored on
VAL with a cheap "probe" model. This picks a feature count/subset that's
shared by all 3 algorithms within a task (fair comparison -- every
algorithm sees the same inputs), and lets the classifiers/regressor ignore
noisy features that don't actually carry signal.
"""

import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

K_CANDIDATES = [8, 12, 16, 20, 26]  # 26 = "keep everything"


def _rank_by_mutual_info(X_train, y_train, feature_names, classification, random_state):
    scorer = mutual_info_classif if classification else mutual_info_regression
    scores = scorer(X_train, y_train, random_state=random_state)
    order = np.argsort(scores)[::-1]
    ranked_names = [feature_names[i] for i in order]
    return ranked_names, order, scores[order]


def select_features_classification(X_train, y_train, X_val, y_val, feature_names, random_state=42):
    """Returns (selected_feature_names, k, ranked_scores_df_rows)."""
    from evaluation import evaluate_classification

    ranked_names, order, scores = _rank_by_mutual_info(
        X_train, y_train, feature_names, classification=True, random_state=random_state
    )

    best = None
    for k in K_CANDIDATES:
        if k > len(feature_names):
            continue
        idx = order[:k]
        probe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ])
        probe.fit(X_train[:, idx], y_train)
        y_pred = probe.predict(X_val[:, idx])
        f1 = evaluate_classification(y_val, y_pred)["F1"]
        if best is None or f1 > best["f1"]:
            best = {"k": k, "f1": f1, "idx": idx}

    selected_names = [feature_names[i] for i in best["idx"]]
    return selected_names, best["idx"], best["k"], list(zip(ranked_names, scores))


def select_features_regression(X_train, y_train, X_val, y_val, feature_names, random_state=42):
    """Returns (selected_feature_names, idx, k, ranked_scores)."""
    from evaluation import evaluate_regression

    ranked_names, order, scores = _rank_by_mutual_info(
        X_train, y_train, feature_names, classification=False, random_state=random_state
    )

    best = None
    for k in K_CANDIDATES:
        if k > len(feature_names):
            continue
        idx = order[:k]
        probe = LinearRegression()
        probe.fit(X_train[:, idx], y_train)
        y_pred = probe.predict(X_val[:, idx])
        mae = evaluate_regression(y_val, y_pred)["MAE"]
        if best is None or mae < best["mae"]:
            best = {"k": k, "mae": mae, "idx": idx}

    selected_names = [feature_names[i] for i in best["idx"]]
    return selected_names, best["idx"], best["k"], list(zip(ranked_names, scores))
