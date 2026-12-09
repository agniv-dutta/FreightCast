from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train, load_validation, load_template
from .models_sklearn import LogHGB, LogRidge
from .validation import evaluate, temporal_folds


def run_cv_and_train_final(save_oof: bool = True) -> Dict:
    df = load_train()
    folds = temporal_folds(df, date_col=config.DATE_COL, gap_days=7)

    cv_rows: List[Dict] = []
    oof_frames: List[pd.DataFrame] = []
    # collect OOF arrays for weight tuning
    oof_ridge_all = []
    oof_hgb_all = []
    oof_y_all = []

    for fold in folds:
        tr = df.iloc[fold.train_idx].copy()
        va = df.iloc[fold.valid_idx].copy()
        if len(va) == 0:
            continue
        cleaner = Cleaner().fit(tr)
        trc = cleaner.transform(tr)
        vac = cleaner.transform(va)
        fb = FeatureBuilder().fit(trc)
        Xtr = fb.transform(trc)
        Xva = fb.transform(vac)
        feat_cols = [c for c in Xtr.columns if np.issubdtype(Xtr[c].dtype, np.number)]
        Xtr2 = Xtr[feat_cols].fillna(0.0).values
        Xva2 = Xva[feat_cols].fillna(0.0).values
        ytr = trc[config.TARGET_COL].astype(float).values
        yva = vac[config.TARGET_COL].astype(float).values

        m_ridge = LogRidge(alpha=1.0).fit(Xtr2, ytr)
        p_ridge = m_ridge.predict(Xva2)
        er = evaluate(yva, p_ridge)
        cv_rows.append({"fold": fold.name, "model": "LogRidge", **er})

        m_hgb = LogHGB(max_depth=6, learning_rate=0.08, max_iter=250).fit(Xtr2, ytr)
        p_hgb = m_hgb.predict(Xva2)
        eh = evaluate(yva, p_hgb)
        cv_rows.append({"fold": fold.name, "model": "LogHGB", **eh})

        # blend (temp 0.5)
        p_blend_tmp = 0.5 * p_ridge + 0.5 * p_hgb
        eb = evaluate(yva, p_blend_tmp)
        cv_rows.append({"fold": fold.name, "model": "Blend_0.5_0.5_tmp", **eb})

        oof_ridge_all.append(p_ridge)
        oof_hgb_all.append(p_hgb)
        oof_y_all.append(yva)

        if save_oof:
            oof = vac[[config.ID_COL, config.DATE_COL, "equipment", "distance"]].copy()
            oof["y_true"] = yva
            oof["pred_loghgb"] = p_hgb
            oof["pred_logridge"] = p_ridge
            oof["pred_blend_tmp"] = p_blend_tmp
            oof["fold"] = fold.name
            oof_frames.append(oof)

    # optimize blend weights on OOF
    oof_r = np.concatenate(oof_ridge_all) if oof_ridge_all else np.array([])
    oof_h = np.concatenate(oof_hgb_all) if oof_hgb_all else np.array([])
    oof_y = np.concatenate(oof_y_all) if oof_y_all else np.array([])
    best_w = 0.5
    best_mae = float("inf")
    for w in np.linspace(0.0, 1.0, 21):
        pred = w * oof_r + (1.0 - w) * oof_h
        mae = float(np.mean(np.abs(oof_y - pred))) if len(oof_y) else float("inf")
        if mae < best_mae:
            best_mae = mae
            best_w = float(w)
    # bias correction on OOF (additive in original scale)
    oof_blend_best = best_w * oof_r + (1.0 - best_w) * oof_h
    bias = float(np.mean(oof_y - oof_blend_best)) if len(oof_y) else 0.0

    cv_rows.append({"fold": "OOF_all", "model": f"Blend_wRidge={best_w:.2f}_bias{bias:.2f}", "mae": best_mae, "rmse": float(np.sqrt(np.mean((oof_y - oof_blend_best) ** 2))) if len(oof_y) else np.nan, "mape": float(np.mean(np.abs((oof_y - oof_blend_best) / np.clip(oof_y, 1e-9, None))) * 100.0) if len(oof_y) else np.nan, "r2": float(1 - np.sum((oof_y - oof_blend_best) ** 2) / np.sum((oof_y - np.mean(oof_y)) ** 2)) if len(oof_y) else np.nan})

    cv_df = pd.DataFrame(cv_rows)
    lines = ["# Model Comparison (temporal CV + OOF blend search)", "", f"Best OOF blend: weight_ridge={best_w:.2f}, weight_hgb={1-best_w:.2f}, bias_correction={bias:.2f}", "", "| " + " | ".join(cv_df.columns) + " |", "| " + " | ".join(["---"] * len(cv_df.columns)) + " |"]
    for _, r in cv_df.iterrows():
        lines.append("| " + " | ".join([str(v) for v in r.values]) + " |")
    (config.PATHS.reports_dir / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")

    if save_oof and oof_frames:
        oof_all = pd.concat(oof_frames, ignore_index=True)
        oof_all["pred_blend_best"] = best_w * oof_all["pred_logridge"].values + (1.0 - best_w) * oof_all["pred_loghgb"].values
        oof_all["pred_blend_best_biascorr"] = oof_all["pred_blend_best"].values + bias
        oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"
        oof_path.parent.mkdir(parents=True, exist_ok=True)
        oof_all.to_csv(oof_path, index=False)

    # Final fit on all train
    cleaner = Cleaner().fit(df)
    dfc = cleaner.transform(df)
    fb = FeatureBuilder().fit(dfc)
    X_all = fb.transform(dfc)
    feat_cols = [c for c in X_all.columns if np.issubdtype(X_all[c].dtype, np.number)]
    X_all2 = X_all[feat_cols].fillna(0.0).values
    y_all = dfc[config.TARGET_COL].astype(float).values

    final_ridge = LogRidge(alpha=1.0).fit(X_all2, y_all)
    final_hgb = LogHGB(max_depth=6, learning_rate=0.08, max_iter=300).fit(X_all2, y_all)

    artifacts = {
        "cleaner": cleaner,
        "feature_builder": fb,
        "model_ridge": final_ridge,
        "model_hgb": final_hgb,
        "model": final_hgb,
        "feat_cols": feat_cols,
        "kind": "blend_logridge_loghgb_oofbest_biascorr",
        "blend_w_ridge": best_w,
        "blend_w_hgb": 1.0 - best_w,
        "bias_correction": bias,
    }
    out_dir = config.PATHS.root / "artifacts"
    out_dir.mkdir(exist_ok=True)
    joblib.dump(artifacts, out_dir / "model_artifacts.joblib")

    # Predict validation (best blend + bias)
    val = load_validation()
    valc = cleaner.transform(val)
    Xv = fb.transform(valc)[feat_cols].fillna(0.0).values
    pred_r = final_ridge.predict(Xv)
    pred_h = final_hgb.predict(Xv)
    preds = best_w * pred_r + (1.0 - best_w) * pred_h + bias
    preds = np.clip(preds, 0.01, None)

    sub = pd.DataFrame({"load_id": val["load_id"].astype(str), "predicted_rate": preds})
    try:
        tmpl = load_template()
        tmpl_ids = list(tmpl["load_id"].astype(str))
        sub = sub.set_index("load_id").loc[tmpl_ids].reset_index()
    except Exception:
        pass
    sub["predicted_rate"] = np.round(sub["predicted_rate"].astype(float), 2)
    (config.PATHS.outputs_dir / "validation_predictions.csv").parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(config.PATHS.outputs_dir / "validation_predictions.csv", index=False)

    return {"cv_rows": len(cv_rows), "n_val": len(sub), "oof_saved": save_oof, "blend_w_ridge": best_w, "bias": bias}
