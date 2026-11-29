"""Data loading, split and pipelines for the regression question (Q3)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import ROOT, SEED

REG_DATA = ROOT / "data" / "california_housing.csv"
REG_SPLIT = ROOT / "data" / "splits_reg.json"
TARGET_R = "MedHouseVal"          # median house value in units of 100,000 USD
FEATURES_R = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]


def load_reg() -> pd.DataFrame:
    return pd.read_csv(REG_DATA)


def make_reg_split(df: pd.DataFrame, seed: int = SEED):
    """60/20/20 random split, stratified on target deciles so each part covers the whole price range."""
    bins = pd.qcut(df[TARGET_R], 10, labels=False, duplicates="drop").values
    idx = np.arange(len(df))
    trainval, test = train_test_split(idx, test_size=0.20, random_state=seed, stratify=bins)
    train, val = train_test_split(trainval, test_size=0.25, random_state=seed, stratify=bins[trainval])
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def load_reg_split():
    df = load_reg()
    idx = json.loads(REG_SPLIT.read_text())
    out = []
    for k in ("train", "val", "test"):
        part = df.iloc[idx[k]].reset_index(drop=True)
        out += [part[FEATURES_R], part[TARGET_R]]
    return tuple(out)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each feature to its [lower, upper] training percentiles (limits learnt on training rows only)."""

    def __init__(self, lower: float = 1.0, upper: float = 99.0):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.percentile(X, self.lower, axis=0)
        self.hi_ = np.percentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def prep_steps(scale: bool = True):
    """Impute -> winsorise -> scale (linear models); impute only for tree models."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps += [("clip", Winsorizer()), ("scale", StandardScaler())]
    return steps


def pipe(model, scale: bool = True) -> Pipeline:
    return Pipeline(prep_steps(scale) + [("model", model)])


def build_reg(name: str) -> Pipeline:
    if name == "dummy":
        return pipe(DummyRegressor(strategy="mean"))
    if name == "ols":
        return pipe(LinearRegression())
    if name == "ridge":
        return pipe(Ridge(random_state=SEED))
    if name == "lasso":
        return pipe(Lasso(max_iter=50_000, random_state=SEED))
    if name == "tree":
        return pipe(DecisionTreeRegressor(random_state=SEED), scale=False)
    if name == "rf":
        return pipe(RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1), scale=False)
    raise ValueError(name)


REG_DISPLAY = {"dummy": "Dummy (mean)", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso",
               "tree": "Decision tree", "rf": "Random forest"}
