from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def get_model(model_name: str):
    """Return a configured sklearn estimator."""
    name = model_name.strip().lower()

    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, solver="liblinear")
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=42)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1,
        )
    if name == "naive_bayes":
        return GaussianNB()

    raise ValueError(
        "Unsupported model. Use one of: logistic_regression, knn, decision_tree, random_forest, naive_bayes"
    )
