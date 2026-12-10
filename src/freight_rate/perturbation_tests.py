from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_validation


def run_perturbations(n: int = 200) -> str:
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    if not artifacts_path.exists():
        return "No artifacts."
    artifacts = joblib.load(artifacts_path)
    cleaner = artifacts["cleaner"]
    fb = artifacts["feature_builder"]
    feat_cols = artifacts.get("feat_cols", [])

    val = load_validation().head(n).copy()
    vac = cleaner.transform(val)
    Xv = fb.transform(vac)
    for c in feat_cols:
        if c not in Xv.columns:
            Xv[c] = 0.0
    Xv2 = Xv[feat_cols].fillna(0.0).values

    def predict_from_X(df_feat):
        # use stored models
        ridge = artifacts.get("model_ridge")
        ens = artifacts.get("model_hgb_ensemble", [])
        lgbm = artifacts.get("model_lgb")
        best_name = artifacts.get("best_name", "ridge_ens")
        best_w = float(artifacts.get("best_w", 0.3))
        bias = float(artifacts.get("bias_correction", 0.0))
        pred_r = ridge.predict(df_feat) if ridge is not None else np.zeros(len(df_feat))
        if ens:
            pred_e = np.mean([m.predict(df_feat) for m in ens], axis=0)
        else:
            pred_e = pred_r
        if best_name == "ridge_ens":
            preds = best_w * pred_r + (1.0 - best_w) * pred_e
        elif best_name == "lgb_ens" and lgbm is not None:
            preds = best_w * lgbm.predict(df_feat) + (1.0 - best_w) * pred_e
        elif best_name == "ridge_lgb" and lgbm is not None:
            preds = best_w * pred_r + (1.0 - best_w) * lgbm.predict(df_feat)
        else:
            preds = pred_e
        return np.clip(preds + bias, 0.01, None)

    base = predict_from_X(Xv2)

    # perturb weight +10%
    vac2 = cleaner.transform(val.copy())
    vac2["weight"] = vac2["weight"] * 1.10
    Xv2b = fb.transform(vac2)
    for c in feat_cols:
        if c not in Xv2b.columns:
            Xv2b[c] = 0.0
    Xv2b = Xv2b[feat_cols].fillna(0.0).values
    p_w = predict_from_X(Xv2b)
    delta_w = float(np.mean(p_w - base))

    lines = [
        "# Perturbation Tests (scaffold)",
        "",
        f"- Sample n={n} from validation",
        f"- +10% weight mean delta (pred): {delta_w:.4f}",
        "- Notes: sign/magnitude should be plausible; this is a quick sanity check.",
    ]
    out = config.PATHS.reports_dir / "perturbation_tests.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    print(run_perturbations())
