"""Load the trained model and generate structured predictions."""

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

if __package__:
    from .features import RAW_FEATURES, engineer_features
else:
    from features import RAW_FEATURES, engineer_features


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"


class ModelPredictor:
    """Provide reusable fraud detection inference."""

    def __init__(self, model_path: str):
        self.model_path = Path(model_path)

        try:
            self.model = joblib.load(self.model_path)
            logger.info("Model loaded successfully.")

        except FileNotFoundError:
            logger.error("Model file not found: %s", self.model_path)
            raise

        except Exception:
            logger.exception("Failed to load the model.")
            raise

    def predict(self, features: list) -> dict:
        """Validate features and return a structured prediction."""

        try:
            if not isinstance(features, list):
                raise TypeError("Features must be provided as a list.")

            if len(features) != len(RAW_FEATURES):
                raise ValueError(
                    f"Expected {len(RAW_FEATURES)} input features."
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in features
            ):
                raise ValueError("All features must be numeric.")

            raw_data = pd.DataFrame(
                [features],
                columns=RAW_FEATURES,
            )

            processed_data = engineer_features(raw_data)

            probabilities = self.model.predict_proba(
                processed_data
            )[0]

            prediction = int(self.model.classes_[probabilities.argmax()])    

            confidence = float(max(probabilities))

            return {
                "status": "success",
                "prediction": prediction,
                "confidence": confidence,
                "label": (
                    "Fraudulent"
                    if prediction == 1
                    else "Non-fraudulent"
                ),
            }

        except Exception as error:
            logger.error("Prediction failed: %s", error)

            return {
                "status": "error",
                "message": str(error),
            }


if __name__ == "__main__":
    predictor = ModelPredictor(str(MODEL_PATH))

    sample_features = [500.0, 2, 1, 0.85]

    result = predictor.predict(sample_features)

    print("\nPrediction result:")
    print(json.dumps(result, indent=4))

    if result["status"] != "success":
        raise SystemExit(1)

    print("\nModel inference: PASSED")