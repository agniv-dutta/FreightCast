from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_validation


def compute_conformal(alpha: float = 0.1) -> tuple[float, float]:
    oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"
    if not oof_path.exists():
        return (0.0, 0.0)
    oof = pd.read_csv(oof_path)
    pred_col = None
    for c in ["pred_blend_best_biascorr", "pred_blend_best", "pred_hgb_ensem3", "pred_loghgb", "pred_logridge"]:
        if c in oof.columns:
            pred_col = c
            break
    if pred_col is None:
        pred_cols = [c for c in oof.columns if c.startswith("pred_")]
        pred_col = pred_cols[0] if pred_cols else None
    if pred_col is None:
        return (0.0, 0.0)
    calib = oof[oof["fold"] == "F4"] if "fold" in oof.columns and "F4" in oof["fold"].unique() else oof
    resid = np.log(np.clip(calib["y_true"].values, 1e-6, None)) - np.log(np.clip(calib[pred_col].values, 1e-6, None))
    q_lo = float(np.quantile(resid, alpha / 2.0))
    q_hi = float(np.quantile(resid, 1.0 - alpha / 2.0))
    return (q_lo, q_hi)


def add_conformal_to_diagnostics(alpha: float = 0.1) -> str:
    q_lo, q_hi = compute_conformal(alpha)
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    if not artifacts_path.exists():
        return "No artifacts"
    artifacts = joblib.load(artifacts_path)
    val = load_validation()
    cleaner = artifacts["cleaner"]
    fb = artifacts["feature_builder"]
    feat_cols = artifacts.get("feat_cols", [])
    vac = cleaner.transform(val)
    Xv = fb.transform(vac)
    for c in feat_cols:
        if c not in Xv.columns:
            Xv[c] = 0.0
    Xv2 = Xv[feat_cols].fillna(0.0).values
    ridge = artifacts.get("model_ridge")
    ens = artifacts.get("model_hgb_ensemble", [])
    lgbm = artifacts.get("model_lgb")
    best_name = artifacts.get("best_name", "ridge_ens")
    best_w = float(artifacts.get("best_w", 0.3))
    bias = float(artifacts.get("bias_correction", 0.0))
    pred_r = ridge.predict(Xv2) if ridge is not None else np.zeros(len(Xv2))
    pred_e = np.mean([m.predict(Xv2) for m in ens], axis=0) if ens else pred_r
    if best_name == "lgb_ens" and lgbm is not None:
        preds = best_w * lgbm.predict(Xv2) + (1.0 - best_w) * pred_e
    elif best_name == "ridge_lgb" and lgbm is not None:
        preds = best_w * pred_r + (1.0 - best_w) * lgbm.predict(Xv2)
    else:
        preds = best_w * pred_r + (1.0 - best_w) * pred_e
    preds = np.clip(preds + bias, 0.01, None)
    logp = np.log(preds)
    p10 = np.exp(logp + q_lo)
    p90 = np.exp(logp + q_hi)
    diag = val[[config.ID_COL]].copy()
    if "equipment" in val.columns:
        diag["equipment"] = val["equipment"].values
    if "distance" in val.columns:
        diag["distance"] = val["distance"].values
    diag["predicted_rate"] = np.round(preds, 2)
    diag["p10"] = np.round(p10, 2)
    diag["p90"] = np.round(p90, 2)
    out = config.PATHS.outputs_dir / "validation_predictions_diagnostics.csv"
    diag.to_csv(out, index=False)
    return str(out)


if __name__ == "__main__":
    print(add_conformal_to_diagnostics(0.1))
