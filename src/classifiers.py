"""Classifier pipelines and tuning grids shared by Q2, Q4 and Q5."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder

from common import BINARY_INT, CATEGORICAL, NUMERIC, SEED, make_preprocessor


def nb_preprocessor(n_bins: int = 5) -> ColumnTransformer:
    """Naive Bayes representation: every feature becomes binary indicators.

    Numerics are quantile-binned (bin edges learnt on training rows only) and one-hot coded;
    categoricals are one-hot coded. BernoulliNB then models each indicator independently.
    """
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("kbins", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile")),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", num, NUMERIC), ("bin", "passthrough", BINARY_INT), ("cat", cat, CATEGORICAL)],
        verbose_feature_names_out=False,
    )


def build(name: str) -> Pipeline:
    if name == "dummy":
        return Pipeline([("pre", make_preprocessor("linear")), ("clf", DummyClassifier(strategy="most_frequent"))])
    if name == "logreg":
        return Pipeline([("pre", make_preprocessor("linear")),
                         ("clf", LogisticRegression(max_iter=5000, random_state=SEED))])
    if name == "nb":
        return Pipeline([("pre", nb_preprocessor()), ("clf", BernoulliNB())])
    if name == "knn":
        return Pipeline([("pre", make_preprocessor("linear")), ("clf", KNeighborsClassifier())])
    raise ValueError(name)


GRIDS = {
    "logreg": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000], "clf__class_weight": [None, "balanced"]},
    "nb": {"pre__num__kbins__n_bins": [2, 3, 5, 10], "clf__alpha": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]},
    "knn": {"clf__n_neighbors": [5, 11, 21, 41, 81, 161], "clf__weights": ["uniform", "distance"]},
}

DISPLAY = {"dummy": "Majority dummy", "logreg": "Logistic regression", "nb": "Naive Bayes (Bernoulli)", "knn": "k-NN"}
