"""Unit tests for model prediction and error handling."""

import pytest

from src.predict import ModelPredictor
from src.train import train_model


@pytest.fixture(scope="module")
def predictor(tmp_path_factory):
    """Train and load an isolated test model."""

    model_path = (
        tmp_path_factory.mktemp("models") / "model.joblib"
    )

    train_model(model_path=model_path)

    return ModelPredictor(str(model_path))


def test_model_loading(predictor):
    assert predictor.model is not None


def test_valid_prediction(predictor):
    result = predictor.predict([500.0, 2, 1, 0.85])

    assert result["status"] == "success"
    assert result["prediction"] in [0, 1]


def test_confidence_range(predictor):
    result = predictor.predict([500.0, 2, 1, 0.85])

    assert 0 <= result["confidence"] <= 1


def test_prediction_label(predictor):
    result = predictor.predict([500.0, 2, 1, 0.85])

    expected_label = (
        "Fraudulent"
        if result["prediction"] == 1
        else "Non-fraudulent"
    )

    assert result["label"] == expected_label


def test_invalid_feature_count(predictor):
    result = predictor.predict([500.0, 2])

    assert result["status"] == "error"


def test_invalid_feature_type(predictor):
    result = predictor.predict(["invalid", 2, 1, 0.85])

    assert result["status"] == "error"


def test_negative_amount(predictor):
    result = predictor.predict([-500.0, 2, 1, 0.85])

    assert result["status"] == "error"


def test_invalid_risk_score(predictor):
    result = predictor.predict([500.0, 2, 1, 1.5])

    assert result["status"] == "error"


def test_missing_model(tmp_path):
    missing_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        ModelPredictor(str(missing_path))


def test_reproducible_prediction(predictor):
    features = [500.0, 2, 1, 0.85]

    first_result = predictor.predict(features)
    second_result = predictor.predict(features)

    assert first_result == second_result