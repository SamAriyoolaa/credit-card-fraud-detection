"""The single Pipeline used for training, cross-validation and prediction.

features -> median imputation -> RobustScaler -> [SMOTE, fit time only] -> model

* RobustScaler (median / IQR) rather than StandardScaler: Amount and several V components have extreme
  tails, and robust scaling keeps those tails from compressing the bulk of the data. Logistic regression
  and SMOTE's nearest-neighbour search are scale-sensitive; tree models are not.
* SMOTE runs *after* scaling, so synthetic frauds are interpolated in the space where distances are
  meaningful, and only inside the imbalanced-learn Pipeline, so it touches training folds only and is
  skipped at prediction time.
"""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import RobustScaler

from . import config
from .features import ENGINEERED, FraudFeatureEngineer


def model_columns() -> list[str]:
    return [c for c in config.NUMERIC_FEATURES if c != "Time"] + ENGINEERED


def build_scaler() -> ColumnTransformer:
    num = SkPipeline([("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler())])
    ct = ColumnTransformer([("num", num, model_columns())], remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def build_pipeline(model, smote: bool = False) -> Pipeline:
    sampler = SMOTE(sampling_strategy=config.SMOTE_RATIO, k_neighbors=5,
                    random_state=config.RANDOM_STATE) if smote else "passthrough"
    return Pipeline([
        ("features", FraudFeatureEngineer()),
        ("scale", build_scaler()),
        ("sampler", sampler),
        ("model", model),
    ])


def transformed_feature_names(fitted_pipeline) -> list[str]:
    return list(fitted_pipeline.named_steps["scale"].get_feature_names_out())
