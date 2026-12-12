import os
from fastapi.testclient import TestClient

# ensure low limit for test
os.environ["RATE_LIMIT_PER_MIN"] = "2"
os.environ["API_KEYS"] = "testkey123"

from service import app as svc_app


def test_rate_limit_blocks_after_limit():
    client = TestClient(svc_app.app)
    payload = {"rows": [{"pickup_lat": 34.0, "pickup_lon": -118.0, "delivery_lat": 36.0, "delivery_lon": -115.0, "distance": 270, "equipment": "Dry Van", "date": "2025-12-01"}]}
    headers = {"X-API-Key": "testkey123"}
    svc_app._rate_buckets.clear()
    r1 = client.post("/predict", json=payload, headers=headers)
    r2 = client.post("/predict", json=payload, headers=headers)
    r3 = client.post("/predict", json=payload, headers=headers)
    # first two allowed through auth+rate (may be 400/503 due to env/artifacts) then third is rate-limited
    assert r3.status_code == 429
