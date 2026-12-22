import numpy as np
import pandas as pd
import pytest
import runpy
import types

from src.features import engineer_features


def valid_input():
    return pd.DataFrame({
        "transaction_amount": [100.0, 200.0],
        "time_since_last_login": [5, 10],
        "is_new_account": [0, 1],
        "device_risk_score": [0.5, 0.8],
    })


def test_engineer_features_calculates_correct_values():
    result = engineer_features(valid_input())

    assert list(result.columns) == [
        "time_since_last_login",
        "is_new_account",
        "amount_log",
        "risk_multiplier",
    ]

    assert result.loc[0, "amount_log"] == pytest.approx(np.log1p(100))
    assert result.loc[0, "risk_multiplier"] == pytest.approx(2.5)


def test_engineer_features_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        engineer_features([100, 200])


def test_engineer_features_rejects_missing_columns():
    df = valid_input().drop(columns=["device_risk_score"])

    with pytest.raises(ValueError, match="Missing features"):
        engineer_features(df)


@pytest.mark.parametrize(
    "column,value,error",
    [
        ("transaction_amount", "invalid", "must be numeric"),
        ("transaction_amount", -1, "cannot be negative"),
        ("time_since_last_login", -1, "Login time cannot be negative"),
        ("is_new_account", 2, "Account status must be 0 or 1"),
        ("device_risk_score", 1.5, "between 0 and 1"),
        ("device_risk_score", float("inf"), "invalid values"),
    ],
)
def test_engineer_features_rejects_invalid_values(
    column, value, error
):
    df = valid_input()

    if value == "invalid":
        df[column] = df[column].astype(object)

    df.loc[0, column] = value

    with pytest.raises(ValueError, match=error):
        engineer_features(df)

def test_features_script_runs_successfully(monkeypatch, capsys):
    fake_loader = types.ModuleType("data_loader")
    fake_loader.load_data = valid_input

    monkeypatch.setitem(
        __import__("sys").modules,
        "data_loader",
        fake_loader
    )

    runpy.run_path("src/features.py", run_name="__main__")

    output = capsys.readouterr().out
    assert "Feature engineering completed." in output
    assert "Feature engineering: PASSED" in output