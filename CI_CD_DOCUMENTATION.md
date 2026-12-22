
# ML CI/CD Pipeline Documentation

## 1. Project Overview

This project implements an automated Continuous Integration and Continuous Deployment (CI/CD) pipeline for a fraud detection machine learning application.

The pipeline uses GitHub Actions to automatically test the application, check model performance, build a Docker image, and simulate deployment to a staging environment.

The objective is to ensure that code changes are tested before they are prepared for deployment.

## 2. CI/CD Architecture

The pipeline follows this sequence:

1. A developer pushes changes to the main branch or creates a pull request targeting main.
2. GitHub Actions starts the testing job.
3. The pipeline installs Python dependencies.
4. Automated tests run, including data validation, unit tests, API tests, and model performance checks.
5. Code coverage is checked and must be at least 80%.
6. If tests pass on a push to main, a Docker image is built.
7. The Docker image is pushed to GitHub Container Registry (GHCR).
8. The deployment job runs a mock staging deployment.
9. If a pipeline job fails, the workflow attempts to send a Slack notification.

### Architecture Flow

Developer Changes
        |
        v
GitHub Actions Trigger
        |
        v
Test Job
        |
        v
Data Validation + Unit Tests
        |
        v
Model Performance Checks
        |
        v
Coverage >= 80%?
        |
        v
Build Docker Image
        |
        v
Push Image to GHCR
        |
        v
Mock Staging Deployment

## 3. Workflow Trigger Conditions

The workflow is defined in:

`.github/workflows/ml-pipeline.yml`

It supports two triggers:

### Pull Requests

When a pull request targets the main branch:

- Automated tests run.
- Code coverage is checked.
- Docker image publishing does not run.
- Staging deployment does not run.

### Pushes to Main

When changes are pushed to main:

- Automated tests run first.
- The Docker image is built only after successful tests.
- The image is pushed to GHCR.
- The staging deployment simulation runs.

Feature branch pull requests cannot trigger deployment.

## 4. Automated Testing

The test job uses:

- Python 3.14
- pytest
- pytest-cov
- Scikit-learn
- FastAPI

The automated tests cover:

- Data loading and validation.
- Feature engineering.
- Model prediction.
- API endpoints and input validation.
- Model performance.

### Model Performance Checks

The model is evaluated using a separate test dataset.

Minimum performance thresholds:

| Metric | Minimum |
|---|---:|
| Accuracy | 95% |
| Fraud Recall | 50% |
| Fraud F1-score | 60% |

The pipeline fails if any of these thresholds are not met.

### Code Coverage

The pipeline requires at least 80% code coverage.

Command:

`pytest tests/ --cov=src --cov-report=term-missing --cov-fail-under=80`

Local test results:

- Tests passed: 64
- Total coverage: 84.53%
- Required coverage: 80%

## 5. Docker Image Build and Registry

Docker is used to package the fraud detection application.

The pipeline publishes images to GitHub Container Registry (GHCR).

Registry:

`ghcr.io`

Image name:

`ghcr.io/ditshego-xobo/mlops-phase3-cicd`

Each image is tagged using the Git commit SHA:

`${{ github.sha }}`

This provides a unique image version for each successful build.

GitHub Actions uses the built-in `GITHUB_TOKEN` secret to authenticate with GHCR.

No registry passwords are hardcoded in the workflow.

## 6. Staging Deployment

The deployment job executes:

`scripts/deploy_staging.sh`

The script receives the Docker image reference and simulates updating the staging environment.

The current implementation is a mock deployment because no live staging server or cloud environment has been configured.

The deployment job runs only when the workflow is processing the main branch and the image build job succeeds.

## 7. Failure Notifications

The workflow includes a failure notification job.

It uses a Slack incoming webhook stored as a GitHub Actions secret:

`SLACK_WEBHOOK_URL`

If the secret is configured, the workflow attempts to send a notification when a pipeline job fails.

If the secret is not configured, the workflow reports that the notification was skipped.

Credentials are not stored directly in the source code.

## 8. Rollback Strategy

If a deployment introduces a problem, the previous working Docker image can be used to restore the application.

Rollback procedure:

1. Identify the last known working Git commit SHA.
2. Locate the Docker image tagged with that SHA in GHCR.
3. Select the previous working image.
4. Update the staging deployment configuration to use that image.
5. Restart the staging application.
6. Run health checks and prediction tests to confirm that the application is working.

Because the current staging deployment is simulated, rollback is documented as a proposed procedure rather than an operation against a live staging server.

## 9. Security Measures

The pipeline follows these security practices:

- Uses GitHub Actions secrets for credentials.
- Uses the built-in GitHub token for registry authentication.
- Avoids hardcoded passwords and access tokens.
- Uses commit SHA image tags instead of the `latest` tag.
- Restricts image publishing and deployment to pushes on main.
- Runs automated tests before image publishing.

## 10. Limitations

The current implementation has the following limitations:

- Staging deployment is simulated.
- No live cloud staging endpoint is connected.
- Slack notifications require a configured webhook secret.
- Model performance thresholds are based on the current synthetic dataset and should be reviewed before real-world use.

## 11. Conclusion

The project demonstrates an automated ML CI/CD workflow using GitHub Actions.

It integrates automated testing, data validation, model performance checks, code coverage enforcement, Docker image publishing, and a staging deployment simulation.

The pipeline provides a foundation for reliable and repeatable deployment of machine learning applications.
