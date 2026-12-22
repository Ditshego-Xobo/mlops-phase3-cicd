"""Load, generate and validate fraud detection data."""

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "transaction_amount",
    "time_since_last_login",
    "is_new_account",
    "device_risk_score",
    "is_fraud",
]


def generate_data(n_samples=10000, random_state=42):
    """Generate reproducible synthetic transaction data."""

    rng = np.random.RandomState(random_state)

    data = {
        "transaction_amount": rng.exponential(
            scale=100, size=n_samples
        ),
        "time_since_last_login": rng.randint(
            0, 30, size=n_samples
        ),
        "is_new_account": rng.choice(
            [0, 1], size=n_samples, p=[0.8, 0.2]
        ),
        "device_risk_score": rng.uniform(
            0, 1, size=n_samples
        ),
    }

    df = pd.DataFrame(data)

    df["is_fraud"] = (
        (df["transaction_amount"] > 200)
        & (df["is_new_account"] == 1)
        & (df["device_risk_score"] > 0.7)
    ).astype(int)

    return df


def validate_data(df):
    """Validate the raw transaction dataset."""

    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    for col in REQUIRED_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{col} must be numeric.")

    if not np.isfinite(df[REQUIRED_COLUMNS].to_numpy()).all():
        raise ValueError("Dataset contains non-finite values.")

    if (df["transaction_amount"] < 0).any():
        raise ValueError("Transaction amounts cannot be negative.")

    if (df["time_since_last_login"] < 0).any():
        raise ValueError("Login time cannot be negative.")

    if not df["device_risk_score"].between(0, 1).all():
        raise ValueError("Device risk scores must be between 0 and 1.")

    if not df["is_new_account"].isin([0, 1]).all():
        raise ValueError("Account status must be 0 or 1.")

    if not df["is_fraud"].isin([0, 1]).all():
        raise ValueError("Fraud labels must be 0 or 1.")

    return df


def load_data(data_path=None):
    """Load a CSV dataset or generate synthetic data."""

    if data_path is None:
        df = generate_data()
    else:
        path = Path(data_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        df = pd.read_csv(path)

    return validate_data(df)


if __name__ == "__main__":
    dataset = load_data()

    print("Data loaded successfully.")
    print(f"Dataset shape: {dataset.shape}")
    print(f"Missing values: {dataset.isnull().sum().sum()}")
    print("\nFraud distribution:")
    print(dataset["is_fraud"].value_counts())
    print("\nData validation: PASSED")