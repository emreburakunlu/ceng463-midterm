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
        [("num", num, NUMERIC), ("bin", SimpleImputer(strategy="most_frequent"), BINARY_INT), ("cat", cat, CATEGORICAL)],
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


# ---------------- Q4: trees and ensembles ----------------
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def build_tree_model(name: str, n_jobs: int = -1) -> Pipeline:
    """Tree-family pipelines: impute + one-hot, no scaling (trees are invariant to monotone scaling)."""
    pre = make_preprocessor("tree")
    if name == "tree":
        clf = DecisionTreeClassifier(random_state=SEED)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=n_jobs)
    elif name == "ada":
        clf = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED), random_state=SEED)
    elif name == "gb":
        clf = GradientBoostingClassifier(random_state=SEED)
    else:
        raise ValueError(name)
    return Pipeline([("pre", pre), ("clf", clf)])


GRIDS_Q4 = {
    "tree": {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
             "clf__min_samples_leaf": [1, 5, 10, 20, 50], "clf__ccp_alpha": [0.0, 0.0005, 0.001, 0.003]},
    "rf": {"clf__max_depth": [5, 8, 12, None], "clf__max_features": ["sqrt", 0.5, 1.0], "clf__min_samples_leaf": [1, 5]},
    "ada": {"clf__n_estimators": [50, 100, 200, 400], "clf__learning_rate": [0.03, 0.1, 0.3, 1.0],
            "clf__estimator__max_depth": [1, 2]},
    "gb": {"clf__n_estimators": [50, 100, 200, 400], "clf__learning_rate": [0.01, 0.03, 0.1, 0.3], "clf__max_depth": [1, 2, 3]},
}
DISPLAY.update({"tree": "Decision tree", "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting"})


# ---------------- Q5: frozen candidates ----------------
import json as _json

CANDIDATES = ["logreg", "nb", "knn", "tree", "rf", "ada", "gb"]


def make_candidate(name: str, n_jobs: int = -1) -> Pipeline:
    """A candidate pipeline with the hyperparameters selected in Q2 (logreg, nb, knn) or Q4 (tree, rf, ada, gb)."""
    from common import TABLES
    if name in ("logreg", "nb", "knn"):
        params = _json.loads((TABLES / "q2_best_params.json").read_text())[name]
        model = build(name)
    else:
        params = _json.loads((TABLES / "q4_best_params.json").read_text())[name]
        model = build_tree_model(name, n_jobs=n_jobs)
    return model.set_params(**params)
