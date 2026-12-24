"""Fixtures from data/sample/creditcard_sample_300.csv: 30 frauds + 270 legitimate transactions
(fraud-enriched so small tests have both classes; the full 150 MB file is not needed)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402

SAMPLE = ROOT / "data" / "sample" / "creditcard_sample_300.csv"


@pytest.fixture
def transactions():
    return data.load_dataset(SAMPLE)


@pytest.fixture
def one_tx(transactions):
    X, _ = transactions
    return {k: float(v) for k, v in X.iloc[0].to_dict().items()}


@pytest.fixture
def tiny_bundle(transactions, tmp_path):
    from sklearn.linear_model import LogisticRegression

    from src.preprocessing import build_pipeline
    from src.train import raw_schema
    from mltoolkit.utils import save_artifact

    X, y = transactions
    pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X, y)
    bundle = {"pipeline": pipe, "threshold": 0.5, "metadata": {"model_name": "test-lr", "schema": raw_schema(X)}}
    path = tmp_path / "model.joblib"
    save_artifact(bundle, path)
    return bundle, path
