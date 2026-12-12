from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_validation, load_template


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation")
    parser.add_argument("--no-stack", action="store_true", help="Do not use exported stack; use model_artifacts blend path.")
    args = parser.parse_args()

    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    if not artifacts_path.exists():
        raise FileNotFoundError(f"Artifacts not found: {artifacts_path}. Run train first.")

    artifacts = joblib.load(artifacts_path)
    cleaner = artifacts["cleaner"]
    fb = artifacts["feature_builder"]
    feat_cols = artifacts.get("feat_cols", [])

    if args.split != "validation":
        raise ValueError("Only split=validation is implemented in this scaffold.")

    val = load_validation()
    valc = cleaner.transform(val)
    Xv = fb.transform(valc)
    for c in feat_cols:
        if c not in Xv.columns:
            Xv[c] = 0.0
    Xv2 = Xv[feat_cols].fillna(0.0).values

    used_stack = False
    stack_path = config.PATHS.root / "artifacts" / "stack.joblib"
    if (not args.no_stack) and stack_path.exists():
        try:
            from .ensemble import StackedRegressor
            stack = StackedRegressor.load(str(stack_path))
            if config.USE_Q50_BLEND and "pred_q50" not in stack.level0_names:
                raise ValueError("configured Q50 blend requires a stack containing pred_q50")
            preds = stack.predict(Xv2)
            used_stack = True
        except Exception:
            used_stack = False
    if not used_stack:
        # fallback to blend logic from artifacts
        ridge = artifacts.get("model_ridge")
        ens = artifacts.get("model_hgb_ensemble", [])
        lgbm = artifacts.get("model_lgb")
        best_name = artifacts.get("best_name", "ridge_ens")
        best_w = float(artifacts.get("best_w", 0.3))
        bias = float(artifacts.get("bias_correction", 0.0))
        residual_model = artifacts.get("residual_model")
        use_residual = bool(artifacts.get("use_residual", False))
        pred_r = ridge.predict(Xv2) if ridge is not None else np.zeros(len(Xv2))
        pred_e = np.mean([m.predict(Xv2) for m in ens], axis=0) if ens else pred_r
        if best_name == "nnls_q50":
            q50_model = artifacts.get("model_q50")
            q50_weights = artifacts.get("q50_blend_weights")
            q50_columns = artifacts.get("q50_blend_columns")
            if q50_model is None or q50_weights is None or not q50_columns:
                raise RuntimeError(
                    "Q50 blend selected but the trained quantile model/weights are missing"
                )
            base_predictions = {
                "ridge": pred_r,
                "hgb_ensem3": pred_e,
                "lgb": lgbm.predict(Xv2) if lgbm is not None else pred_e,
                "q50": np.asarray(q50_model.predict(Xv2), dtype=float),
            }
            preds = sum(
                float(q50_weights[index]) * base_predictions[column]
                for index, column in enumerate(q50_columns)
            )
        elif best_name == "lgb_ens" and lgbm is not None:
            preds = best_w * lgbm.predict(Xv2) + (1.0 - best_w) * pred_e
        elif best_name == "ridge_lgb" and lgbm is not None:
            preds = best_w * pred_r + (1.0 - best_w) * lgbm.predict(Xv2)
        else:
            preds = best_w * pred_r + (1.0 - best_w) * pred_e
        preds = np.clip(preds + bias, 0.01, None)
        if use_residual and residual_model is not None:
            Xrv = pd.DataFrame({"base": preds, "dist": valc["distance"].fillna(0.0).astype(float).values})
            if "equipment" in valc.columns:
                for eq in ["Dry Van", "Reefer", "Flatbed"]:
                    Xrv[f"eq_{eq}"] = (valc["equipment"].astype(str) == eq).astype(float).values
            preds = np.clip(preds + residual_model.predict(Xrv.values), 0.01, None)

    sub = pd.DataFrame({"load_id": val["load_id"].astype(str), "predicted_rate": preds})
    try:
        tmpl = load_template()
        tmpl_ids = list(tmpl["load_id"].astype(str))
        sub = sub.set_index("load_id").loc[tmpl_ids].reset_index()
    except Exception:
        pass
    assert len(sub) == 12000
    assert sub["load_id"].is_unique
    assert (sub["predicted_rate"] > 0).all()
    sub["predicted_rate"] = sub["predicted_rate"].round(2)
    out_dir = config.PATHS.outputs_dir
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "validation_predictions.csv"
    sub.to_csv(out_path, index=False)
    print(f"Wrote {out_path} rows={len(sub)} min={sub['predicted_rate'].min():.2f} median={sub['predicted_rate'].median():.2f} max={sub['predicted_rate'].max():.2f} used_stack={used_stack}")


if __name__ == "__main__":
    main()
