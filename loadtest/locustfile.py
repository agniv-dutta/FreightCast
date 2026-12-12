import os

from locust import HttpUser, between, task


API_KEY = os.getenv("LOADTEST_API_KEY", "freightcast-loadtest-key")


def _row(index: int) -> dict:
    return {
        "pickup_lat": 34.05 + index * 0.001,
        "pickup_lon": -118.24,
        "delivery_lat": 36.17,
        "delivery_lon": -115.14,
        "distance": 270 + index,
        "equipment": "Dry Van",
        "weight": 32000,
        "date": "2025-12-01",
        "market_index": 1.0,
        "quote_signal": 0.0,
        "pickup": "Los Angeles",
        "delivery": "Las Vegas",
    }


class FreightCastUser(HttpUser):
    host = "http://127.0.0.1:8000"
    wait_time = between(0.05, 0.2)

    def on_start(self):
        self.client.headers.update({"X-API-Key": API_KEY})
        self.single_payload = {"rows": [_row(0)]}
        self.batch_payload = {"rows": [_row(i) for i in range(16)]}

    @task(3)
    def predict_single(self):
        with self.client.post("/predict", json=self.single_payload, name="/predict single", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:200]}")

    @task(1)
    def predict_batch(self):
        with self.client.post("/predict", json=self.batch_payload, name="/predict batch", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:200]}")
