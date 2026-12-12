from __future__ import annotations

import hmac
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
ARTIFACTS = ROOT / "artifacts" / "model_artifacts.joblib"

def _max_batch_size() -> int:
    return int(os.getenv("MAX_BATCH_SIZE", "256"))


def _rate_limit_per_min() -> int:
    return int(os.getenv("RATE_LIMIT_PER_MIN", "100"))


def _api_keys_raw() -> str:
    return os.getenv("API_KEYS", "testkey123")

app = FastAPI(title="FreightCast Predict API", version="0.3")

# simple in-memory rate limiter: key -> deque of timestamps
_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


def _get_api_keys() -> List[str]:
    keys = [k.strip() for k in _api_keys_raw().split(",") if k.strip()]
    return keys


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> str:
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")
    keys = _get_api_keys()
    ok = any(hmac.compare_digest(x_api_key, k) for k in keys)
    if not ok:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key


def rate_limit(key: str = Depends(require_api_key)):
    now = time.time()
    window = 60.0
    q = _rate_buckets[key]
    while q and (now - q[0]) > window:
        q.popleft()
    if len(q) >= _rate_limit_per_min():
        raise HTTPException(status_code=429, detail="Rate limit exceeded", headers={"Retry-After": "60"})
    q.append(now)
    return key


class Row(BaseModel):
    pickup_lat: float
    pickup_lon: float
    delivery_lat: float
    delivery_lon: float
    distance: float = Field(gt=0)
    equipment: str
    weight: Optional[float] = None
    date: str
    market_index: Optional[float] = None
    quote_signal: Optional[float] = None
    pickup: Optional[str] = None
    delivery: Optional[str] = None

    @field_validator("equipment")
    @classmethod
    def equipment_allowed(cls, v: str) -> str:
        allowed = {"Dry Van", "Reefer", "Flatbed"}
        if v not in allowed:
            raise ValueError(f"equipment must be one of {sorted(allowed)}")
        return v


class PredictRequest(BaseModel):
    rows: List[Row] = Field(min_length=1)

    @field_validator("rows")
    @classmethod
    def rows_limit(cls, v: List[Row]) -> List[Row]:
        if len(v) > _max_batch_size():
            raise ValueError(f"batch size exceeds MAX_BATCH_SIZE={_max_batch_size()}")
        return v


_metrics = {"requests": 0, "errors": 0, "latencies": []}


def _load_artifacts():
    if not ARTIFACTS.exists():
        raise FileNotFoundError(f"Missing artifacts: {ARTIFACTS}")
    return joblib.load(ARTIFACTS)


@app.get("/health")
def health():
    return {"status": "ok", "artifacts_present": ARTIFACTS.exists()}


@app.get("/metrics")
def metrics():
    lat = _metrics["latencies"][-1000:]
    avg = float(np.mean(lat)) if lat else 0.0
    p95 = float(np.percentile(lat, 95)) if lat else 0.0
    lines = [
        "# HELP freightcast_requests_total Total requests",
        "# TYPE freightcast_requests_total counter",
        f"freightcast_requests_total {_metrics['requests']}",
        "# HELP freightcast_errors_total Total errors",
        "# TYPE freightcast_errors_total counter",
        f"freightcast_errors_total {_metrics['errors']}",
        "# HELP freightcast_request_latency_avg_ms Avg latency ms (last 1000)",
        "# TYPE freightcast_request_latency_avg_ms gauge",
        f"freightcast_request_latency_avg_ms {avg:.3f}",
        "# HELP freightcast_request_latency_p95_ms P95 latency ms (last 1000)",
        "# TYPE freightcast_request_latency_p95_ms gauge",
        f"freightcast_request_latency_p95_ms {p95:.3f}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


@app.post("/predict")
def predict(req: PredictRequest, _rk: str = Depends(rate_limit)):
    t0 = time.perf_counter()
    _metrics["requests"] += 1
    try:
        artifacts = _load_artifacts()
    except Exception as e:
        _metrics["errors"] += 1
        raise HTTPException(status_code=503, detail=str(e))
    df = pd.DataFrame([r.model_dump() for r in req.rows])
    try:
        cleaner = artifacts["cleaner"]
        fb = artifacts["feature_builder"]
        feat_cols = artifacts.get("feat_cols", [])
        ridge = artifacts.get("model_ridge")
        ens = artifacts.get("model_hgb_ensemble", [])
        lgbm = artifacts.get("model_lgb")
        best_name = artifacts.get("best_name", "ridge_ens")
        best_w = float(artifacts.get("best_w", 0.3))
        bias = float(artifacts.get("bias_correction", 0.0))
        residual_model = artifacts.get("residual_model")
        use_residual = bool(artifacts.get("use_residual", False))
        dfc = cleaner.transform(df)
        Xv = fb.transform(dfc)
        for c in feat_cols:
            if c not in Xv.columns:
                Xv[c] = 0.0
        Xv2 = Xv[feat_cols].fillna(0.0).values
        pred_r = ridge.predict(Xv2) if ridge is not None else np.zeros(len(Xv2))
        pred_e = np.mean([m.predict(Xv2) for m in ens], axis=0) if ens else pred_r
        if best_name == "lgb_ens" and lgbm is not None:
            preds = best_w * lgbm.predict(Xv2) + (1.0 - best_w) * pred_e
        elif best_name == "ridge_lgb" and lgbm is not None:
            preds = best_w * pred_r + (1.0 - best_w) * lgbm.predict(Xv2)
        else:
            preds = best_w * pred_r + (1.0 - best_w) * pred_e
        preds = np.clip(preds + bias, 0.01, None)
        if use_residual and residual_model is not None:
            Xrv = pd.DataFrame({"base": preds, "dist": dfc["distance"].fillna(0.0).astype(float).values})
            if "equipment" in dfc.columns:
                for eq in ["Dry Van", "Reefer", "Flatbed"]:
                    Xrv[f"eq_{eq}"] = (dfc["equipment"].astype(str) == eq).astype(float).values
            preds = np.clip(preds + residual_model.predict(Xrv.values), 0.01, None)
        dt = (time.perf_counter() - t0) * 1000.0
        _metrics["latencies"].append(dt)
        return {"predictions": [float(round(float(p), 2)) for p in preds]}
    except Exception as e:
        _metrics["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))
