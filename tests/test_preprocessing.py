import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config, data
from src.preprocessing import build_pipeline, model_columns


def test_load_raw_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_raw(tmp_path / "missing.csv")
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"Time": [0], "Amount": [1.0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        data.load_raw(bad)


def test_clean_removes_duplicates_and_validates():
    raw = data.load_raw(config.ROOT / "data/sample/creditcard_sample_300.csv")
    doubled = pd.concat([raw, raw.head(5)], ignore_index=True)
    assert len(data.clean(doubled)) == len(raw)
    bad = raw.copy()
    bad.loc[0, "Class"] = 2
    with pytest.raises(ValueError, match="0/1"):
        data.clean(bad)
    bad = raw.copy()
    bad.loc[0, "Amount"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        data.clean(bad)


def test_pipeline_output(transactions):
    X, y = transactions
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    Z = pipe[:-1].transform(X)
    assert list(Z.columns) == model_columns() and not Z.isna().any().any()
    # RobustScaler: training medians become 0
    assert np.allclose(Z.median(), 0, atol=1e-9)


def realistic(transactions):
    """10 frauds + 270 legitimate (3.7%), below the 1:10 SMOTE target ratio."""
    X, y = transactions
    keep = y.index[(y == 0)].union(y.index[y == 1][:10])
    return X.loc[keep], y.loc[keep]


def test_smote_only_runs_at_fit_time(transactions):
    X, y = realistic(transactions)
    pipe = build_pipeline(LogisticRegression(max_iter=2000), smote=True).fit(X, y)
    sampler = pipe.named_steps["sampler"]
    assert sampler.sampling_strategy == config.SMOTE_RATIO
    # at prediction time the sampler is skipped: one probability per input row, no synthetic rows
    assert len(pipe.predict_proba(X)) == len(X)
    assert len(pipe[:2].transform(X)) == len(X)


def test_smote_resamples_to_ratio(transactions):
    X, y = realistic(transactions)
    pipe = build_pipeline(LogisticRegression(max_iter=2000), smote=True)
    Zt = pipe[:2].fit_transform(X, y)
    _, y_res = pipe.named_steps["sampler"].fit_resample(Zt, y)
    n_legit = int((y == 0).sum())
    assert int(y_res.sum()) == pytest.approx(config.SMOTE_RATIO * n_legit, abs=1)
    assert int((y_res == 0).sum()) == n_legit            # legitimate rows are untouched


def test_scaler_fitted_on_training_rows_only(transactions):
    X, y = transactions
    tr = X.iloc[:150]
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(tr, y.iloc[:150])
    scaler = pipe.named_steps["scale"].named_transformers_["num"].named_steps["scale"]
    feats = pipe.named_steps["features"].transform(tr)[model_columns()]
    assert np.allclose(scaler.center_, feats.median().to_numpy())
