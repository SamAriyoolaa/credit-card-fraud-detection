"""Feature engineering and the Isolation Forest classifier wrapper.

V1-V28 are principal components released by the data owner (the original card, merchant and customer
fields are confidential), so domain engineering is limited to the two raw fields, Time and Amount.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import IsolationForest

ENGINEERED = ["hour_of_day", "log_amount", "is_zero_amount"]


class FraudFeatureEngineer(TransformerMixin, BaseEstimator):
    """Stateless features from Time and Amount.

    * ``hour_of_day`` = (Time / 3600) mod 24. Time counts seconds from the first transaction of a
      two-day window; the window is assumed to start at midnight. Transactions between 1 am and 6 am
      are few, and about 5 times as likely to be fraudulent as the rest (0.65% vs 0.14%, training split).
    * ``log_amount`` = log1p(Amount): amounts span EUR 0 to 25,691 and are heavily right-skewed.
    * ``is_zero_amount``: zero-amount transactions (card verification checks) are about 8 times as
      common among frauds as among legitimate transactions (4.8% vs 0.6%).
    Raw ``Time`` is dropped after deriving the hour: as a counter over two days it would only let a
    model memorise when the fraud bursts in this sample happened.
    If ``Time`` is missing at prediction time, ``hour_of_day`` is left missing and imputed.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        time = pd.to_numeric(df["Time"], errors="coerce") if "Time" in df else pd.Series(np.nan, index=df.index)
        amount = pd.to_numeric(df["Amount"], errors="coerce").clip(lower=0)
        df["hour_of_day"] = (time / 3600) % 24
        df["log_amount"] = np.log1p(amount)
        df["is_zero_amount"] = (amount == 0).astype(float)
        return df.drop(columns=[c for c in ("Time",) if c in df])

    def get_feature_names_out(self, input_features=None):
        base = [c for c in self.feature_names_in_ if c != "Time"]
        return np.asarray(base + [c for c in ENGINEERED if c not in base], dtype=object)


class IsolationForestClassifier(ClassifierMixin, BaseEstimator):
    """Isolation Forest exposed as a scikit-learn classifier.

    The forest is fitted **without labels** (``y`` is ignored), which is how it would be used where
    fraud labels are scarce or late. ``predict_proba`` maps the anomaly score (-score_samples) to
    [0, 1] with the min/max seen on the training data; the mapping is monotone, so ranking metrics
    (ROC-AUC, PR-AUC) are those of the raw score. The decision threshold is then tuned on labelled
    out-of-fold data like every other model, which is the only place labels are used.
    """

    def __init__(self, n_estimators: int = 300, max_samples="auto", contamination="auto",
                 max_features: float = 1.0, random_state: int | None = None, n_jobs: int | None = None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        self.forest_ = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                       contamination=self.contamination, max_features=self.max_features,
                                       random_state=self.random_state, n_jobs=self.n_jobs).fit(X)
        s = -self.forest_.score_samples(X)
        self.score_min_, self.score_max_ = float(s.min()), float(s.max())
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        return self

    def anomaly_score(self, X) -> np.ndarray:
        return -self.forest_.score_samples(X)

    def predict_proba(self, X) -> np.ndarray:
        span = max(self.score_max_ - self.score_min_, 1e-12)
        p = np.clip((self.anomaly_score(X) - self.score_min_) / span, 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
