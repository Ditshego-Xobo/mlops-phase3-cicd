"""Train, evaluate and save the fraud detection model."""

import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.data_loader import load_data
from src.features import engineer_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"


def train_model(
    data_path=None,
    model_path=MODEL_PATH,
    n_estimators=100,
    max_depth=10,
    random_state=42,
):
    """Train and save a reproducible Random Forest model."""

    print("Loading data...")
    data = load_data(data_path)

    print("Engineering features...")
    X = engineer_features(data)
    y = data["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
    )

    print(f"Training dataset shape: {X_train.shape}")
    print(f"Testing dataset shape: {X_test.shape}")

    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=max_depth,
    random_state=random_state,
    n_jobs=1,
)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\nModel evaluation:")
    print(f"Model accuracy: {accuracy:.4f}")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    print(f"Model saved to: {model_path}")
    print("Model training: PASSED")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the fraud detection model."
    )

    parser.add_argument("--data-path", default=None)
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()

    train_model(
        data_path=args.data_path,
        model_path=args.model_path,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )