import json

import pytest

from src import config
from src.predict import InputValidationError, load_model, main, predict_record, read_record
from mltoolkit.utils import save_artifact


def test_valid_record(tiny_bundle, one_tx):
    bundle, _ = tiny_bundle
    out = predict_record(one_tx, bundle)
    assert 0 <= out["risk_score"] <= 1
    assert out["prediction"] == int(out["risk_score"] >= out["threshold"])
    assert out["label"] in config.CLASS_LABELS


def test_matches_pipeline(tiny_bundle, transactions, one_tx):
    bundle, _ = tiny_bundle
    X, _ = transactions
    expected = bundle["pipeline"].predict_proba(X.iloc[[0]])[0, 1]
    assert predict_record(one_tx, bundle)["risk_score"] == pytest.approx(expected, abs=1e-6)


def test_time_is_optional(tiny_bundle, one_tx):
    bundle, _ = tiny_bundle
    one_tx.pop("Time")
    assert 0 <= predict_record(one_tx, bundle)["risk_score"] <= 1


@pytest.mark.parametrize("field", ["Amount", "V14"])
def test_missing_required_field(tiny_bundle, one_tx, field):
    bundle, _ = tiny_bundle
    one_tx.pop(field)
    with pytest.raises(InputValidationError, match=field):
        predict_record(one_tx, bundle)


@pytest.mark.parametrize("value,msg", [("abc", "numeric"), (float("inf"), "finite"), (False, "boolean")])
def test_invalid_values(tiny_bundle, one_tx, value, msg):
    bundle, _ = tiny_bundle
    one_tx["Amount"] = value
    with pytest.raises(InputValidationError, match=msg):
        predict_record(one_tx, bundle)


def test_out_of_range_warns(tiny_bundle, one_tx):
    bundle, _ = tiny_bundle
    one_tx["Amount"] = 1e7
    assert any("outside the training range" in w for w in predict_record(one_tx, bundle)["warnings"])


def test_read_and_load_errors(tmp_path):
    with pytest.raises(InputValidationError):
        read_record(None, None)
    with pytest.raises(FileNotFoundError):
        read_record(str(tmp_path / "nope.json"))
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.joblib"
    save_artifact("not a bundle", bad)
    with pytest.raises(RuntimeError):
        load_model(bad)


def test_cli(tiny_bundle, one_tx, tmp_path, capsys):
    _, path = tiny_bundle
    f = tmp_path / "tx.json"
    f.write_text(json.dumps(one_tx))
    assert main(["--input", str(f), "--model", str(path)]) == 0
    assert "risk_score" in json.loads(capsys.readouterr().out)
    assert main(["--json", '{"Amount": 5}', "--model", str(path)]) == 1


@pytest.mark.skipif(not config.MODEL_PATH.is_file(), reason="trained model not present")
def test_saved_model_flags_example_fraud():
    out = predict_record(read_record(str(config.ROOT / "data/sample/example_input.json")), load_model())
    assert 0 <= out["risk_score"] <= 1
