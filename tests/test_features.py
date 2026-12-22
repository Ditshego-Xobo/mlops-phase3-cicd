"""Unit tests for feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.features import MODEL_FEATURES, engineer_features


def sample_data():
    """Create a sample transaction."""

    return pd.DataFrame({
        "transaction_amount": [500.0],
        "time_since_last_login": [2],
        "is_new_account": [1],
        "device_risk_score": [0.85],
    })


def test_feature_shape():
    result = engineer_features(sample_data())

    assert result.shape == (1, 4)


def test_feature_order():
    result = engineer_features(sample_data())

    assert result.columns.tolist() == MODEL_FEATURES


def test_amount_log():
    result = engineer_features(sample_data())

    assert np.isclose(
        result["amount_log"].iloc[0],
        np.log1p(500.0),
    )


def test_risk_multiplier():
    result = engineer_features(sample_data())

    assert np.isclose(
        result["risk_multiplier"].iloc[0],
        1.7,
    )


def test_missing_column():
    data = sample_data().drop(
        columns=["transaction_amount"]
    )

    with pytest.raises(ValueError):
        engineer_features(data)


def test_negative_amount():
    data = sample_data()
    data["transaction_amount"] = -100.0

    with pytest.raises(ValueError):
        engineer_features(data)


def test_invalid_risk_score():
    data = sample_data()
    data["device_risk_score"] = 1.5

    with pytest.raises(ValueError):
        engineer_features(data)


def test_missing_value():
    data = sample_data()
    data["transaction_amount"] = np.nan

    with pytest.raises(ValueError):
        engineer_features(data)