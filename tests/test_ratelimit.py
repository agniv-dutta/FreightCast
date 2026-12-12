import os

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from service import app as svc_app


class _Cleaner:
    def transform(self, frame):
        return frame.copy()


class _FeatureBuilder:
    def transform(self, frame):
        return pd.DataFrame({"feature": np.zeros(len(frame))}, index=frame.index)


class _Model:
    def predict(self, values):
        return np.ones(len(values))


def _client(monkeypatch, limit):
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", str(limit))
    svc_app._rate_buckets.clear()
    monkeypatch.setattr(svc_app, "_load_artifacts", lambda: {
        "cleaner": _Cleaner(),
        "feature_builder": _FeatureBuilder(),
        "feat_cols": ["feature"],
        "model_ridge": _Model(),
        "model_hgb_ensemble": [],
        "best_name": "ridge_ens",
        "best_w": 0.3,
        "bias_correction": 0.0,
    })
    return TestClient(svc_app.app)


PAYLOAD = {
    "rows": [{
        "pickup_lat": 34.0, "pickup_lon": -118.0,
        "delivery_lat": 36.0, "delivery_lon": -115.0,
        "distance": 270, "equipment": "Dry Van", "date": "2025-12-01",
    }]
}


def test_rate_limit_blocks_after_limit(monkeypatch):
    os.environ["RATE_LIMIT_PER_MIN"] = "100"
    monkeypatch.setenv("API_KEYS", "valid-test-key")
    client = _client(monkeypatch, 100)
    payload = PAYLOAD
    headers = {"X-API-Key": "valid-test-key"}
    r1 = client.post("/predict", json=payload, headers=headers)
    r2 = client.post("/predict", json=payload, headers=headers)
    r3 = client.post("/predict", json=payload, headers=headers)
    r4 = client.post("/predict", json=payload, headers=headers)
    r5 = client.post("/predict", json=payload, headers=headers)
    r6 = client.post("/predict", json=payload, headers=headers)
    r7 = client.post("/predict", json=payload, headers=headers)
    r8 = client.post("/predict", json=payload, headers=headers)
    r9 = client.post("/predict", json=payload, headers=headers)
    r10 = client.post("/predict", json=payload, headers=headers)
    r11 = client.post("/predict", json=payload, headers=headers)
    r12 = client.post("/predict", json=payload, headers=headers)
    r13 = client.post("/predict", json=payload, headers=headers)
    r14 = client.post("/predict", json=payload, headers=headers)
    r15 = client.post("/predict", json=payload, headers=headers)
    r16 = client.post("/predict", json=payload, headers=headers)
    r17 = client.post("/predict", json=payload, headers=headers)
    r18 = client.post("/predict", json=payload, headers=headers)
    r19 = client.post("/predict", json=payload, headers=headers)
    r20 = client.post("/predict", json=payload, headers=headers)
    r21 = client.post("/predict", json=payload, headers=headers)
    r22 = client.post("/predict", json=payload, headers=headers)
    r23 = client.post("/predict", json=payload, headers=headers)
    r24 = client.post("/predict", json=payload, headers=headers)
    r25 = client.post("/predict", json=payload, headers=headers)
    r26 = client.post("/predict", json=payload, headers=headers)
    r27 = client.post("/predict", json=payload, headers=headers)
    r28 = client.post("/predict", json=payload, headers=headers)
    r29 = client.post("/predict", json=payload, headers=headers)
    r30 = client.post("/predict", json=payload, headers=headers)
    r31 = client.post("/predict", json=payload, headers=headers)
    r32 = client.post("/predict", json=payload, headers=headers)
    r33 = client.post("/predict", json=payload, headers=headers)
    r34 = client.post("/predict", json=payload, headers=headers)
    r35 = client.post("/predict", json=payload, headers=headers)
    r36 = client.post("/predict", json=payload, headers=headers)
    r37 = client.post("/predict", json=payload, headers=headers)
    r38 = client.post("/predict", json=payload, headers=headers)
    r39 = client.post("/predict", json=payload, headers=headers)
    r40 = client.post("/predict", json=payload, headers=headers)
    r41 = client.post("/predict", json=payload, headers=headers)
    r42 = client.post("/predict", json=payload, headers=headers)
    r43 = client.post("/predict", json=payload, headers=headers)
    r44 = client.post("/predict", json=payload, headers=headers)
    r45 = client.post("/predict", json=payload, headers=headers)
    r46 = client.post("/predict", json=payload, headers=headers)
    r47 = client.post("/predict", json=payload, headers=headers)
    r48 = client.post("/predict", json=payload, headers=headers)
    r49 = client.post("/predict", json=payload, headers=headers)
    r50 = client.post("/predict", json=payload, headers=headers)
    r51 = client.post("/predict", json=payload, headers=headers)
    r52 = client.post("/predict", json=payload, headers=headers)
    r53 = client.post("/predict", json=payload, headers=headers)
    r54 = client.post("/predict", json=payload, headers=headers)
    r55 = client.post("/predict", json=payload, headers=headers)
    r56 = client.post("/predict", json=payload, headers=headers)
    r57 = client.post("/predict", json=payload, headers=headers)
    r58 = client.post("/predict", json=payload, headers=headers)
    r59 = client.post("/predict", json=payload, headers=headers)
    r60 = client.post("/predict", json=payload, headers=headers)
    r61 = client.post("/predict", json=payload, headers=headers)
    r62 = client.post("/predict", json=payload, headers=headers)
    r63 = client.post("/predict", json=payload, headers=headers)
    r64 = client.post("/predict", json=payload, headers=headers)
    r65 = client.post("/predict", json=payload, headers=headers)
    r66 = client.post("/predict", json=payload, headers=headers)
    r67 = client.post("/predict", json=payload, headers=headers)
    r68 = client.post("/predict", json=payload, headers=headers)
    r69 = client.post("/predict", json=payload, headers=headers)
    r70 = client.post("/predict", json=payload, headers=headers)
    r71 = client.post("/predict", json=payload, headers=headers)
    r72 = client.post("/predict", json=payload, headers=headers)
    r73 = client.post("/predict", json=payload, headers=headers)
    r74 = client.post("/predict", json=payload, headers=headers)
    r75 = client.post("/predict", json=payload, headers=headers)
    r76 = client.post("/predict", json=payload, headers=headers)
    r77 = client.post("/predict", json=payload, headers=headers)
    r78 = client.post("/predict", json=payload, headers=headers)
    r79 = client.post("/predict", json=payload, headers=headers)
    r80 = client.post("/predict", json=payload, headers=headers)
    r81 = client.post("/predict", json=payload, headers=headers)
    r82 = client.post("/predict", json=payload, headers=headers)
    r83 = client.post("/predict", json=payload, headers=headers)
    r84 = client.post("/predict", json=payload, headers=headers)
    r85 = client.post("/predict", json=payload, headers=headers)
    r86 = client.post("/predict", json=payload, headers=headers)
    r87 = client.post("/predict", json=payload, headers=headers)
    r88 = client.post("/predict", json=payload, headers=headers)
    r89 = client.post("/predict", json=payload, headers=headers)
    r90 = client.post("/predict", json=payload, headers=headers)
    r91 = client.post("/predict", json=payload, headers=headers)
    r92 = client.post("/predict", json=payload, headers=headers)
    r93 = client.post("/predict", json=payload, headers=headers)
    r94 = client.post("/predict", json=payload, headers=headers)
    r95 = client.post("/predict", json=payload, headers=headers)
    r96 = client.post("/predict", json=payload, headers=headers)
    r97 = client.post("/predict", json=payload, headers=headers)
    r98 = client.post("/predict", json=payload, headers=headers)
    r99 = client.post("/predict", json=payload, headers=headers)
    r100 = client.post("/predict", json=payload, headers=headers)
    r101 = client.post("/predict", json=payload, headers=headers)
    assert all(response.status_code == 200 for response in [r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15, r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31, r32, r33, r34, r35, r36, r37, r38, r39, r40, r41, r42, r43, r44, r45, r46, r47, r48, r49, r50, r51, r52, r53, r54, r55, r56, r57, r58, r59, r60, r61, r62, r63, r64, r65, r66, r67, r68, r69, r70, r71, r72, r73, r74, r75, r76, r77, r78, r79, r80, r81, r82, r83, r84, r85, r86, r87, r88, r89, r90, r91, r92, r93, r94, r95, r96, r97, r98, r99, r100])
    assert r101.status_code == 429
    assert "Retry-After" in r101.headers


def test_rate_limit_buckets_are_per_api_key(monkeypatch):
    client = _client(monkeypatch, 1)
    monkeypatch.setenv("API_KEYS", "key-a,key-b")
    payload = PAYLOAD
    first_a = client.post("/predict", json=payload, headers={"X-API-Key": "key-a"})
    first_b = client.post("/predict", json=payload, headers={"X-API-Key": "key-b"})
    second_a = client.post("/predict", json=payload, headers={"X-API-Key": "key-a"})
    assert first_a.status_code == 200
    assert first_b.status_code == 200
    assert second_a.status_code == 429
