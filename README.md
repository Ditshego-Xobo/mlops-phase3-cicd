# Fraud Detection – MLOps Phase 3: Automated CI/CD Pipeline

## Project Overview

This project demonstrates an automated Continuous Integration and Continuous Deployment (CI/CD) pipeline for a machine learning fraud detection system.

The project builds on the Phase 2 Fraud Detection API by introducing GitHub Actions to automate model training, testing, Docker image creation and staging deployment.

The pipeline helps ensure that code changes are tested and validated before a new Docker image is published.

## Technologies Used

- Python 3.14
- FastAPI
- Scikit-learn
- Pandas and NumPy
- Pytest and pytest-cov
- GitHub Actions
- Docker and Docker Buildx
- GitHub Container Registry (GHCR)
- Locust

## Project Structure

```text
mlops-phase3-cicd/
│
├── .github/
│   └── workflows/
│       └── ml-pipeline.yml
│
├── scripts/
│   └── deploy_staging.sh
│
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── predict.py
│   └── train.py
│
├── tests/
│   ├── test_api.py
│   ├── test_data_loader.py
│   ├── test_feature_validation.py
│   ├── test_features.py
│   ├── test_model_performance.py
│   └── test_predict.py
│
├── models/
├── main.py
├── schemas.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── CI_CD_DOCUMENTATION.md
├── README.md
└── load_test_report.md
```

## CI/CD Pipeline Architecture

The project uses GitHub Actions to automate the machine learning delivery process.

The pipeline consists of three main jobs:

### 1. Test Job

- Installs project dependencies.
- Trains the machine learning model.
- Runs automated unit and data validation tests.
- Checks model performance.
- Measures test coverage.
- Requires a minimum test coverage of 80%.

### 2. Build and Push Job

- Runs after the test job succeeds.
- Builds the Docker image.
- Authenticates with GitHub Container Registry using GitHub Actions secrets.
- Publishes the Docker image to GHCR.
- Tags the image using the Git commit SHA.

### 3. Deploy to Staging Job

- Runs after the Docker image is successfully published.
- Executes the staging deployment script.
- Simulates updating the staging environment.

**Note:** The current staging deployment is a mock deployment. No live cloud staging endpoint has been configured.

## Workflow Triggers

The GitHub Actions workflow is triggered by:

| Event | Pipeline behaviour |
|---|---|
| Pull request to main | Runs automated tests |
| Push to main | Runs tests, builds and pushes the Docker image, then runs the staging deployment |
| Feature branch pull request | Tests only; no deployment |

Docker image building and deployment are restricted to pushes to the main branch.

## Automated Testing and Model Performance

The project includes tests for:

- Data loading and validation.
- Feature engineering.
- Prediction functionality.
- API endpoints.
- Model performance.

The model performance checks enforce these minimum thresholds:

| Metric | Minimum requirement |
|---|---:|
| Accuracy | 95% |
| Fraud Recall | 50% |
| Fraud F1-score | 60% |
| Test Coverage | 80% |

The successful test run achieved:

- 64 tests passed.
- 84.53% test coverage.

## Docker Image Registry

The Docker image is published to GitHub Container Registry.

Registry:

```text
ghcr.io/ditshego-xobo/mlops-phase3-cicd
```

Each image is tagged using the corresponding Git commit SHA to support version tracking and rollback.

## Running the Project Locally

### 1. Install dependencies

```powershell
py -m pip install -r requirements-dev.txt
```

### 2. Train the model

```powershell
py -m src.train
```

### 3. Run automated tests

```powershell
py -m pytest tests/ --cov=src --cov-report=term-missing --cov-fail-under=80
```

### 4. Start the API using Docker

```powershell
docker compose up -d --build
```

### 5. Check API health

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### 6. Open API documentation

```text
http://localhost:8000/docs
```

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | Checks API and model health |
| `/predict` | POST | Returns a fraud prediction |
| `/docs` | GET | Interactive API documentation |

## Failure Notifications

The workflow includes a failure notification job using a Slack webhook.

The webhook URL is configured through the GitHub repository secret:

```text
SLACK_WEBHOOK_URL
```

No webhook credentials are stored directly in the source code.

If the secret is not configured, the notification is skipped.

## Rollback Strategy

Docker images are tagged using Git commit SHAs.

If a deployment introduces a problem, a previously successful image can be identified and used to restore the staging environment.

The rollback procedure is documented in `CI_CD_DOCUMENTATION.md`.

Rollback has been documented as a procedure but has not been automated or tested against a live staging environment.

## Documentation

For additional technical details, see:

- `CI_CD_DOCUMENTATION.md` – CI/CD architecture, triggers, security, deployment and rollback.
- `load_test_report.md` – Phase 2 API performance testing results.

## Project Goal

The goal of this project is to demonstrate how machine learning applications can be tested, packaged, versioned and delivered through an automated CI/CD pipeline using modern MLOps tools.
