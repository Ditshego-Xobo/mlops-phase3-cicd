
"""Performance checks for the fraud detection model."""

from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from src.data_loader import load_data
from src.features import engineer_features
from src.train import train_model


def test_model_performance():
    """Ensure the model meets minimum performance thresholds."""

    data = load_data()

    X = engineer_features(data)
    y = data["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = train_model()

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    fraud_recall = recall_score(
        y_test, predictions, zero_division=0
    )
    fraud_f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Fraud recall: {fraud_recall:.4f}")
    print(f"Fraud F1-score: {fraud_f1:.4f}")

    assert accuracy >= 0.95
    assert fraud_recall >= 0.50
    assert fraud_f1 >= 0.60
