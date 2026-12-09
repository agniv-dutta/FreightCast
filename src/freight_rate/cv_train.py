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

        # simple blend
        p_blend = 0.5 * p_ridge + 0.5 * p_hgb
        eb = evaluate(yva, p_blend)
        cv_rows.append({"fold": fold.name, "model": "Blend_0.5_0.5", **eb})

        if save_oof:
            oof = vac[[config.ID_COL, config.DATE_COL, "equipment", "distance"]].copy()
            oof["y_true"] = yva
            oof["pred_loghgb"] = p_hgb
            oof["pred_logridge"] = p_ridge
            oof["pred_blend"] = p_blend
            oof["fold"] = fold.name
            oof_frames.append(oof)

    cv_df = pd.DataFrame(cv_rows)
    lines = ["# Model Comparison (temporal CV)", "", "| " + " | ".join(cv_df.columns) + " |", "| " + " | ".join(["---"] * len(cv_df.columns)) + " |"]
    for _, r in cv_df.iterrows():
        lines.append("| " + " | ".join([str(v) for v in r.values]) + " |")
    (config.PATHS.reports_dir / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")

    if save_oof and oof_frames:
        oof_all = pd.concat(oof_frames, ignore_index=True)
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
        "model": final_hgb,  # backward compat
        "feat_cols": feat_cols,
        "kind": "blend_logridge_loghgb_0.5_0.5",
    }
    out_dir = config.PATHS.root / "artifacts"
    out_dir.mkdir(exist_ok=True)
    joblib.dump(artifacts, out_dir / "model_artifacts.joblib")

    # Predict validation (blend)
    val = load_validation()
    valc = cleaner.transform(val)
    Xv = fb.transform(valc)[feat_cols].fillna(0.0).values
    pred_r = final_ridge.predict(Xv)
    pred_h = final_hgb.predict(Xv)
    preds = 0.5 * pred_r + 0.5 * pred_h

    sub = pd.DataFrame({"load_id": val["load_id"].astype(str), "predicted_rate": preds})
    try:
        tmpl = load_template()
        tmpl_ids = list(tmpl["load_id"].astype(str))
        sub = sub.set_index("load_id").loc[tmpl_ids].reset_index()
    except Exception:
        pass
    sub["predicted_rate"] = np.clip(sub["predicted_rate"].astype(float), 0.01, None).round(2)
    (config.PATHS.outputs_dir / "validation_predictions.csv").parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(config.PATHS.outputs_dir / "validation_predictions.csv", index=False)

    return {"cv_rows": len(cv_rows), "n_val": len(sub), "oof_saved": save_oof}
