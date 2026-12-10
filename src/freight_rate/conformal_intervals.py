from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_validation


def _pick_oof_pred_col(oof: pd.DataFrame) -> str | None:
    for c in [
        "pred_blend_best_biascorr",
        "pred_blend_best",
        "pred_hgb_ensem3",
        "pred_loghgb",
        "pred_logridge",
        "pred_loglgb",
    ]:
        if c in oof.columns:
            return c
    pred_cols = [c for c in oof.columns if c.startswith("pred_")]
    return pred_cols[0] if pred_cols else None


def compute_conformal(alpha: float = 0.1) -> tuple[float, float, dict]:
    oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"
    if not oof_path.exists():
        return (0.0, 0.0, {"error": "no oof_predictions.csv"})
    oof = pd.read_csv(oof_path)
    pred_col = _pick_oof_pred_col(oof)
    if pred_col is None:
        return (0.0, 0.0, {"error": "no pred column in OOF"})
    calib = oof[oof["fold"] == "F4"] if "fold" in oof.columns and "F4" in oof["fold"].unique() else oof
    y = np.clip(calib["y_true"].values.astype(float), 1e-6, None)
    p = np.clip(calib[pred_col].values.astype(float), 1e-6, None)
    resid = np.log(y) - np.log(p)
    q_lo = float(np.quantile(resid, alpha / 2.0))
    q_hi = float(np.quantile(resid, 1.0 - alpha / 2.0))
    # coverage on calib
    lo = np.exp(np.log(p) + q_lo)
    hi = np.exp(np.log(p) + q_hi)
    cover = float(np.mean((y >= lo) & (y <= hi)))
    meta = {"pred_col": pred_col, "calib_rows": int(len(calib)), "coverage_calib": cover, "alpha": alpha}
    return (q_lo, q_hi, meta)


def add_conformal_to_diagnostics(alpha: float = 0.1) -> str:
    q_lo, q_hi, meta = compute_conformal(alpha)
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

    # write report
    report = {
        "alpha": alpha,
        "q_lo_log_resid": q_lo,
        "q_hi_log_resid": q_hi,
        **meta,
        "note": "Intervals are log-space conformal-style quantiles from OOF calibration (not guaranteed coverage on validation).",
    }
    (config.PATHS.reports_dir / "e1_conformal_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# E1: Conformal-style intervals (implemented)",
        "",
        "## Method",
        "- Compute log residuals `r = log(y) - log(pred)` on OOF calibration rows (prefer fold F4 if present, else all OOF).",
        "- Use quantiles `q_lo = Q_{alpha/2}(r)`, `q_hi = Q_{1-alpha/2}(r)`.",
        "- For any prediction `p`, interval is `[exp(log(p)+q_lo), exp(log(p)+q_hi)]`.",
        "",
        "## Report",
        "```json",
        json.dumps(report, indent=2),
        "```",
        "",
        "Artifacts: `outputs/validation_predictions_diagnostics.csv`, `reports/e1_conformal_report.json`.",
    ]
    (config.PATHS.reports_dir / "e1_conformal.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    print(add_conformal_to_diagnostics(0.1))
