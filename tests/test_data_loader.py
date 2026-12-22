
import pandas as pd
import pytest

from src.data_loader import generate_data, validate_data, load_data


def test_generate_data():
    df = generate_data(n_samples=100)

    assert len(df) == 100
    assert "is_fraud" in df.columns
    assert df["is_fraud"].isin([0, 1]).all()


def test_generate_data_is_reproducible():
    df1 = generate_data(n_samples=50, random_state=42)
    df2 = generate_data(n_samples=50, random_state=42)

    pd.testing.assert_frame_equal(df1, df2)


def test_validate_data_accepts_valid_data():
    df = generate_data(n_samples=50)

    result = validate_data(df)

    assert result.equals(df)


def test_validate_data_rejects_empty_data():
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_data(df)


def test_validate_data_rejects_missing_column():
    df = generate_data(n_samples=10).drop(columns=["is_fraud"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(df)


def test_validate_data_rejects_missing_values():
    df = generate_data(n_samples=10)
    df.loc[0, "transaction_amount"] = None

    with pytest.raises(ValueError, match="missing values"):
        validate_data(df)


def test_validate_data_rejects_non_numeric_data():
    df = generate_data(n_samples=10)
    df["transaction_amount"] = "invalid"

    with pytest.raises(ValueError, match="must be numeric"):
        validate_data(df)


def test_validate_data_rejects_infinite_values():
    df = generate_data(n_samples=10)
    df.loc[0, "device_risk_score"] = float("inf")

    with pytest.raises(ValueError, match="non-finite"):
        validate_data(df)


@pytest.mark.parametrize(
    "column,value,error",
    [
        ("transaction_amount", -1, "cannot be negative"),
        ("time_since_last_login", -1, "Login time cannot be negative"),
        ("device_risk_score", 1.5, "between 0 and 1"),
        ("is_new_account", 2, "Account status must be 0 or 1"),
        ("is_fraud", 2, "Fraud labels must be 0 or 1"),
    ],
)
def test_validate_data_rejects_invalid_values(column, value, error):
    df = generate_data(n_samples=10)
    df.loc[0, column] = value

    with pytest.raises(ValueError, match=error):
        validate_data(df)


def test_load_data_generates_synthetic_data():
    df = load_data()

    assert not df.empty
    assert len(df) == 10000


def test_load_data_rejects_missing_file():
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_data("missing_dataset.csv")


def test_load_data_reads_csv(tmp_path):
    df = generate_data(n_samples=20)
    csv_path = tmp_path / "transactions.csv"
    df.to_csv(csv_path, index=False)

    loaded_df = load_data(csv_path)

    assert len(loaded_df) == 20

    pd.testing.assert_frame_equal(
        loaded_df,
        df,
        check_exact=False,
        check_dtype=False,
        rtol=1e-10
    )
    
