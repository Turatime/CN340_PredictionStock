"""ML model: logistic regression on the 5 features (6 parameters)."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)).fit(X, y)


def prob_up(model, X):
    return model.predict_proba(X)[:, 1]
