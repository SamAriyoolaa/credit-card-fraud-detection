"""Candidate models and their documented search spaces.

Imbalance strategies compared:
* class weights (``class_weight="balanced"``, XGBoost ``scale_pos_weight``),
* SMOTE to a 1:10 fraud:legitimate ratio inside the training fold,
* threshold tuning (every model, in src/train.py, on out-of-fold predictions),
* Isolation Forest, an unsupervised anomaly detector that needs no labels to fit.
Random Forest is run with class weights only: with 227,000 training rows a SMOTE variant would add
20 minutes of compute, and the SMOTE effect is measured on the two other supervised models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from . import config
from .features import IsolationForestClassifier
from .preprocessing import build_pipeline, transformed_feature_names

# legitimate / fraud ratio after de-duplication (283,253 / 473)
SCALE_POS_WEIGHT = 599.0


@dataclass
class ModelSpec:
    name: str
    factory: Callable
    param_grid: dict = field(default_factory=dict)
    search: str = "grid"
    n_iter: int = 10
    imbalance: str = "class weights"
    smote: bool = False

    def build(self):
        return build_pipeline(self.factory(), smote=self.smote)


def _lr(weighted: bool):
    return lambda: LogisticRegression(solver="liblinear", class_weight="balanced" if weighted else None,
                                      max_iter=2000, random_state=config.RANDOM_STATE)


def _rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", max_samples=0.3,
                                  n_jobs=config.N_JOBS, random_state=config.RANDOM_STATE)


def _xgb(weighted: bool):
    return lambda: XGBClassifier(n_estimators=400, learning_rate=0.05, tree_method="hist",
                                 scale_pos_weight=SCALE_POS_WEIGHT if weighted else 1.0,
                                 eval_metric="aucpr", n_jobs=config.N_JOBS,
                                 random_state=config.RANDOM_STATE, verbosity=0)


def _iforest():
    return IsolationForestClassifier(n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=config.N_JOBS)


LR_GRID = {"model__C": [0.001, 0.01, 0.1, 1.0], "model__l1_ratio": [0.0, 1.0]}   # 0 = L2, 1 = L1
RF_GRID = {"model__max_depth": [8, 16, None], "model__min_samples_leaf": randint(1, 20),
           "model__max_features": ["sqrt", 0.3, 0.5]}
XGB_GRID = {
    "model__max_depth": randint(2, 7),
    "model__learning_rate": loguniform(0.02, 0.2),
    "model__n_estimators": randint(200, 700),
    "model__min_child_weight": randint(1, 10),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.5, 0.5),
    "model__reg_lambda": loguniform(0.5, 20),
}
# With SMOTE the classes are already 1:10, so XGBoost's own reweighting is switched off (factor 1).
IF_GRID = {"model__max_samples": [256, 2048, 0.1], "model__max_features": [0.5, 1.0]}


def get_model_specs(fitted: dict | None = None) -> list[ModelSpec]:
    return [
        ModelSpec("Logistic Regression (class weights)", _lr(True), LR_GRID),
        ModelSpec("Logistic Regression (SMOTE)", _lr(False), LR_GRID, imbalance="SMOTE 1:10", smote=True),
        ModelSpec("Random Forest (class weights)", _rf, RF_GRID, search="random", n_iter=6),
        ModelSpec("XGBoost (class weights)", _xgb(True), XGB_GRID, search="random", n_iter=10),
        ModelSpec("XGBoost (SMOTE)", _xgb(False), XGB_GRID, search="random", n_iter=10,
                  imbalance="SMOTE 1:10", smote=True),
        ModelSpec("Isolation Forest (unsupervised)", _iforest, IF_GRID, imbalance="none (anomaly score)"),
    ]


COMPLEXITY = {"Logistic Regression": 0, "XGBoost": 1, "Random Forest": 2, "Isolation Forest": 3}


def complexity_rank(name: str) -> int:
    base = next((r for p, r in COMPLEXITY.items() if name.startswith(p)), 9)
    return 2 * base + (1 if "SMOTE" in name else 0)   # SMOTE adds a step, so ties go to class weights


def native_importance(pipeline) -> pd.Series | None:
    model = pipeline.named_steps["model"]
    names = transformed_feature_names(pipeline)
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
    if hasattr(model, "coef_"):
        return pd.Series(np.abs(model.coef_[0]), index=names).sort_values(ascending=False)
    return None


def linear_coefficients(pipeline) -> pd.Series:
    model = pipeline.named_steps["model"]
    s = pd.Series(model.coef_[0], index=transformed_feature_names(pipeline))
    return s.reindex(s.abs().sort_values(ascending=False).index)
