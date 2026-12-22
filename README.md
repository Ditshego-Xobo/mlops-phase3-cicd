# Fraud Detection API – MLOps Phase 2

## Project Overview

This project packages and serves a machine learning fraud detection model through a REST API using FastAPI.

The API accepts transaction-related features, validates incoming data, and returns a fraud prediction with a confidence score.

The project also uses Docker for containerization and Locust for performance testing.

## Technologies Used

- Python
- FastAPI
- Pydantic
- Scikit-learn
- Docker
- Docker Compose
- Locust
- Pytest

## Project Structure

```text
mlops-phase2-serving/
├── main.py
├── schemas.py
├── locustfile.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── load_test_report.md
├── README.md
├── models/
├── src/
└── tests/
```

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | Checks API and model health |
| `/predict` | POST | Returns a fraud prediction |
| `/docs` | GET | Interactive Swagger documentation |

## Running the Project with Docker

Build and start the API:

```bash
docker compose up -d --build
```

Check container status:

```bash
docker compose ps
```

Check API health:

```bash
curl http://localhost:8000/health
```

Open the interactive API documentation:

```text
http://localhost:8000/docs
```

## Prediction Example

Send a POST request to `/predict` with:

```json
{
  "features": [500, 2, 1, 0.85]
}
```

The API returns a prediction, confidence score and classification label.

## Testing

Run automated tests:

```bash
py -m pytest tests/ -v
```

Run the Locust performance test:

```bash
py -m locust -f locustfile.py --headless -u 10 -r 2 -t 30s --host http://localhost:8000
```

## Load Test Results

The API was tested with 10 simulated users over 30 seconds.

| Metric | Result |
|---|---:|
| Total requests | 3,651 |
| Failed requests | 0 |
| Throughput | 122.98 requests/second |
| Average response time | 75 ms |
| 95th percentile latency | 150 ms |

The API met the assignment's throughput target of at least 50 requests per second and its 95th percentile latency target of below 200 ms under this test configuration.

See `load_test_report.md` for the detailed report.

## Project Goal

The goal of this project is to demonstrate how a trained machine learning model can be deployed, accessed through an API, containerized, validated and tested under simulated traffic.
