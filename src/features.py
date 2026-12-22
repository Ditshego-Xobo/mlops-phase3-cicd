"""Reusable feature engineering for fraud detection."""

import numpy as np
import pandas as pd


RAW_FEATURES = [
    "transaction_amount",
    "time_since_last_login",
    "is_new_account",
    "device_risk_score",
]

MODEL_FEATURES = [
    "time_since_last_login",
    "is_new_account",
    "amount_log",
    "risk_multiplier",
]


def engineer_features(df):
    """Transform raw transactions into model-ready features."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = [
        col for col in RAW_FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    features = df[RAW_FEATURES].copy()

    for col in RAW_FEATURES:
        if not pd.api.types.is_numeric_dtype(features[col]):
            raise ValueError(f"{col} must be numeric.")

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Features contain invalid values.")

    if (features["transaction_amount"] < 0).any():
        raise ValueError("Transaction amount cannot be negative.")

    if (features["time_since_last_login"] < 0).any():
        raise ValueError("Login time cannot be negative.")

    if not features["is_new_account"].isin([0, 1]).all():
        raise ValueError("Account status must be 0 or 1.")

    if not features["device_risk_score"].between(0, 1).all():
        raise ValueError("Device risk score must be between 0 and 1.")

    features["amount_log"] = np.log1p(
        features["transaction_amount"]
    )

    features["risk_multiplier"] = (
        features["device_risk_score"]
        * features["time_since_last_login"]
    )

    return features[MODEL_FEATURES]


if __name__ == "__main__":
    from data_loader import load_data

    data = load_data()
    X = engineer_features(data)

    print("Feature engineering completed.")
    print(f"Original dataset shape: {data.shape}")
    print(f"Engineered features shape: {X.shape}")
    print(f"Feature columns: {X.columns.tolist()}")
    print(f"Missing values: {X.isnull().sum().sum()}")
    print("\nSample engineered features:")
    print(X.head())
    print("\nFeature engineering: PASSED")