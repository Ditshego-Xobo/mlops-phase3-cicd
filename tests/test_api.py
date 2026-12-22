"""Automated tests for the fraud detection REST API."""

import pytest
from fastapi.testclient import TestClient

from main import app
from src.predict import ModelPredictor, MODEL_PATH

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["version"] == "2.0.0"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_valid_prediction(client):
    response = client.post(
        "/predict",
        json={"features": [500.0, 2, 1, 0.85]},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "success"
    assert result["prediction"] in [0, 1]
    assert 0 <= result["confidence"] <= 1
    assert result["label"] in [
        "Fraudulent",
        "Non-fraudulent",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"features": [500, 2]},
        {"features": [500, 2, 1, 0.85, 10]},
        {"features": ["500", 2, 1, 0.85]},
        {"features": [-500, 2, 1, 0.85]},
        {"features": [500, -2, 1, 0.85]},
        {"features": [500, 2, 3, 0.85]},
        {"features": [500, 2, 1, 1.5]},
        {"features": [500, 2, True, 0.85]},
        {"features": [500, 2, 1, None]},
        {"features": []},
        {},
        {
            "features": [500, 2, 1, 0.85],
            "unexpected": 10,
        },
    ],
)
def test_invalid_payloads(client, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert response.json()["status"] == "error"


def test_malformed_json(client):
    response = client.post(
        "/predict",
        content="{invalid json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_model_unavailable(client, monkeypatch):
    monkeypatch.setattr(app.state, "predictor", None)

    health = client.get("/health")

    assert health.status_code == 503
    assert health.json()["model_loaded"] is False

    prediction = client.post(
        "/predict",
        json={"features": [500, 2, 1, 0.85]},
    )

    assert prediction.status_code == 503


def test_internal_server_error(client, monkeypatch):

    def failing_prediction(features):
        raise RuntimeError("Simulated model failure")

    # Create an independent predictor for this test.
    predictor = ModelPredictor(str(MODEL_PATH))

    # Simulate an internal prediction failure.
    monkeypatch.setattr(
        predictor,
        "predict",
        failing_prediction,
    )

    # Ensure the API uses our test predictor.
    monkeypatch.setattr(
        app.state,
        "predictor",
        predictor,
        raising=False,
    )

    response = client.post(
        "/predict",
        json={"features": [500, 2, 1, 0.85]},
    )

    assert response.status_code == 500
    assert response.json()["status"] == "error"
    assert "Simulated model failure" not in response.text


def test_unknown_endpoint(client):
    response = client.get("/unknown")

    assert response.status_code == 404
    assert response.json()["status"] == "error"