from fastapi.testclient import TestClient
from service import app as svc_app


def test_predict_missing_api_key_returns_401():
    client = TestClient(svc_app.app)
    payload = {"rows": [{"pickup_lat": 34.0, "pickup_lon": -118.0, "delivery_lat": 36.0, "delivery_lon": -115.0, "distance": 270, "equipment": "Dry Van", "date": "2025-12-01"}]}
    r = client.post("/predict", json=payload)
    assert r.status_code == 401


def test_predict_invalid_api_key_returns_401():
    client = TestClient(svc_app.app)
    payload = {"rows": [{"pickup_lat": 34.0, "pickup_lon": -118.0, "delivery_lat": 36.0, "delivery_lon": -115.0, "distance": 270, "equipment": "Dry Van", "date": "2025-12-01"}]}
    r = client.post("/predict", json=payload, headers={"X-API-Key": "wrongkey"})
    assert r.status_code == 401
