from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
ARTIFACTS = ROOT / "artifacts" / "model_artifacts.joblib"

app = FastAPI(title="FreightCast Predict API", version="0.1")


class PredictRequest(BaseModel):
    rows: list[dict]


def _load_artifacts():
    if not ARTIFACTS.exists():
        raise FileNotFoundError(f"Missing artifacts: {ARTIFACTS}")
    return joblib.load(ARTIFACTS)


@app.get("/health")
def health():
    return {"status": "ok", "artifacts_present": ARTIFACTS.exists()}


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        artifacts = _load_artifacts()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))

    df = pd.DataFrame(req.rows)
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
        return {"predictions": [float(round(float(p), 2)) for p in preds]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
