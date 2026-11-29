"""Shared helpers for the CENG463 take-home: data loading, fixed split, preprocessing.

Every question imports from here so that Q1, Q2, Q4 and Q5 use the same data, split and seed.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 463
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
SPLIT_PATH = ROOT / "data" / "splits.json"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

TARGET = "Churn"
ID_COL = "customerID"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_INT = ["SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def load_raw() -> pd.DataFrame:
    """Raw CSV exactly as downloaded (TotalCharges is still a string column)."""
    return pd.read_csv(DATA_PATH)


def load_clean(drop_duplicates: bool = True) -> pd.DataFrame:
    """Typed data. Blank TotalCharges become NaN (kept, imputed later inside the pipeline).

    Rows with identical feature values (ignoring customerID and the label) are removed, keeping the first one,
    so a copy of a row cannot end up in both training and evaluation data.
    """
    df = load_raw()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip().replace("", np.nan))
    if drop_duplicates:
        feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET)]
        df = df.loc[~df.duplicated(subset=feature_cols, keep="first")]
    return df.reset_index(drop=True)


def split_indices(y: pd.Series, seed: int = SEED, val_size: float = 0.20, test_size: float = 0.20,
                  stratify: bool = True) -> dict[str, np.ndarray]:
    """Train/validation/test index split (default 60/20/20), stratified on the label."""
    idx = np.arange(len(y))
    strat = y.values if stratify else None
    trainval, test = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
    strat_tv = y.values[trainval] if stratify else None
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(trainval, test_size=rel_val, random_state=seed, stratify=strat_tv)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def get_xy(df: pd.DataFrame):
    X = df.drop(columns=[TARGET, ID_COL])
    y = (df[TARGET] == "Yes").astype(int)
    return X, y


def load_split():
    """Return (X_train, y_train, X_val, y_val, X_test, y_test) using the frozen split in data/splits.json.

    The split is created once by q1_data_prep.py and never changed afterwards.
    """
    df = load_clean()
    X, y = get_xy(df)
    idx = json.loads(SPLIT_PATH.read_text())
    parts = []
    for name in ("train", "val", "test"):
        i = np.array(idx[name])
        parts += [X.iloc[i].reset_index(drop=True), y.iloc[i].reset_index(drop=True)]
    return tuple(parts)


def make_preprocessor(kind: str = "linear") -> ColumnTransformer:
    """Leakage-safe preprocessing. Fit it only on training data (inside each CV fold).

    kind="linear": median-impute + standardise numerics, one-hot categoricals (LR, k-NN, SVM-like models).
    kind="tree":   median-impute numerics without scaling, one-hot categoricals (trees and ensembles).
    """
    if kind == "linear":
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    elif kind == "tree":
        num = Pipeline([("impute", SimpleImputer(strategy="median"))])
    else:
        raise ValueError(kind)
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", num, NUMERIC), ("bin", SimpleImputer(strategy="most_frequent"), BINARY_INT), ("cat", cat, CATEGORICAL)],
        verbose_feature_names_out=False,
    )


def environment_summary() -> dict:
    import matplotlib
    import scipy
    import sklearn
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "seed": SEED,
    }
