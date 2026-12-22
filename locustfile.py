
"""Locust load tests for the fraud detection API."""

from locust import HttpUser, task, constant


class FraudAPIUser(HttpUser):
    """Simulate users making requests to the fraud detection API."""

    wait_time = constant(0)

    @task(9)
    def valid_prediction(self):
        payload = {
            "features": [500, 2, 1, 0.85]
        }

        with self.client.post(
            "/predict",
            json=payload,
            name="/predict [valid]",
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(
                    f"Expected 200, received {response.status_code}"
                )

    @task(1)
    def invalid_prediction(self):
        payload = {
            "features": [-100, 2, 1, 0.85]
        }

        with self.client.post(
            "/predict",
            json=payload,
            name="/predict [invalid]",
            catch_response=True
        ) as response:
            if response.status_code == 422:
                response.success()
            else:
                response.failure(
                    f"Expected 422, received {response.status_code}"
                )
