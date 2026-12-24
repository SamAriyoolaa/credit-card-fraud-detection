import numpy as np
import pandas as pd
import pytest

from mltoolkit.classification import choose_threshold, expected_cost
from src.features import FraudFeatureEngineer, IsolationForestClassifier


def tx(time=0.0, amount=10.0):
    row = {"Time": time, "Amount": amount, **{f"V{i}": 0.0 for i in range(1, 29)}}
    return pd.DataFrame([row])


def test_hour_of_day_wraps_over_two_days():
    fe = FraudFeatureEngineer()
    for seconds, hour in [(0, 0), (3600 * 5.5, 5.5), (3600 * 25, 1), (172_792, 47.998 % 24)]:
        out = fe.fit_transform(tx(time=seconds))
        assert out["hour_of_day"].iloc[0] == pytest.approx(hour, abs=1e-3)
    assert "Time" not in fe.transform(tx())


def test_amount_features():
    out = FraudFeatureEngineer().fit_transform(pd.concat([tx(amount=0), tx(amount=99)], ignore_index=True))
    assert out["is_zero_amount"].tolist() == [1.0, 0.0]
    assert out["log_amount"].tolist() == pytest.approx([0.0, np.log(100)])


def test_missing_time_gives_missing_hour():
    df = tx().drop(columns=["Time"])
    out = FraudFeatureEngineer().fit(tx()).transform(df)
    assert np.isnan(out["hour_of_day"].iloc[0])


def test_feature_names_match_output():
    fe = FraudFeatureEngineer().fit(tx())
    assert list(fe.get_feature_names_out()) == list(fe.transform(tx()).columns)


def test_isolation_forest_ranks_anomalies_higher():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, size=(2000, 4))
    outliers = rng.normal(6, 1, size=(20, 4))
    X = np.vstack([normal, outliers])
    clf = IsolationForestClassifier(n_estimators=100, random_state=0).fit(X)   # no labels used
    p = clf.predict_proba(X)
    assert p.shape == (2020, 2) and np.allclose(p.sum(axis=1), 1)
    assert ((p >= 0) & (p <= 1)).all()
    assert p[2000:, 1].mean() > p[:2000, 1].mean() + 0.3
    assert list(clf.classes_) == [0, 1]


def test_cost_threshold_matches_brute_force():
    rng = np.random.default_rng(1)
    y = (rng.random(30000) < 0.002).astype(int)
    p = np.clip(rng.normal(0.2 + 0.5 * y, 0.15), 0, 1)
    t = choose_threshold(y, p, ("cost", 10, 150))
    brute = min(np.unique(p), key=lambda g: expected_cost(y, p, g, 10, 150))
    assert expected_cost(y, p, t, 10, 150) == expected_cost(y, p, brute, 10, 150)


def test_cost_threshold_flags_nothing_when_alarms_too_expensive():
    y = np.array([0] * 99 + [1])
    p = np.linspace(0, 1, 100)[::-1]           # the fraud has the lowest score
    t = choose_threshold(y, p, ("cost", 1000, 1))
    assert (p >= t).sum() == 0


def test_pca_variance_profile_on_sample(transactions):
    from src.pca_analysis import variance_profile
    X, _ = transactions
    prof = variance_profile(X)
    assert list(prof.index) == [f"V{i}" for i in range(1, 29)]
    assert prof["cumulative_share"].iloc[-1] == pytest.approx(1.0)
    assert (prof["share"] > 0).all()
