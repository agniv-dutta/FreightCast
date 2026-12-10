from __future__ import annotations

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

try:
    import lightgbm as lgb

    HAS_LGB = True
except Exception:
    HAS_LGB = False


class LogLGB:
    def __init__(self):
        self.model = None

    def fit(self, X, y):
        y_log = np.log1p(np.clip(np.asarray(y, dtype=float), 0, None))
        self.model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=-1,
        )
        self.model.fit(X, y_log)
        return self

    def predict(self, X):
        pred = np.expm1(self.model.predict(X))
        return np.clip(pred, 1.0, None)


def _fit_hgb_ensemble(X, y, seeds=(42, 43, 44)):
    models = []
    for s in seeds:
        from sklearn.ensemble import HistGradientBoostingRegressor

        y_log = np.log1p(np.clip(np.asarray(y, dtype=float), 0, None))
        est = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=250, random_state=s)
        est.fit(X, y_log)
        m = LogHGB()
        m.model = est
        models.append(m)
    return models


def _pred_ensemble(models, X):
    preds = [m.predict(X) for m in models]
    return np.mean(np.vstack(preds), axis=0)


def run_cv_and_train_final(save_oof: bool = True) -> Dict:
    df = load_train()
    folds = temporal_folds(df, date_col=config.DATE_COL, gap_days=7)

    cv_rows: List[Dict] = []
    oof_frames: List[pd.DataFrame] = []
    oof_ridge_all, oof_hgb_all, oof_ens_all, oof_lgb_all, oof_y_all = [], [], [], [], []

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
        cv_rows.append({"fold": fold.name, "model": "LogRidge", **evaluate(yva, p_ridge)})
        oof_ridge_all.append(p_ridge)

        m_hgb = LogHGB(max_depth=6, learning_rate=0.08, max_iter=250).fit(Xtr2, ytr)
        p_hgb = m_hgb.predict(Xva2)
        cv_rows.append({"fold": fold.name, "model": "LogHGB", **evaluate(yva, p_hgb)})
        oof_hgb_all.append(p_hgb)

        ens_models = _fit_hgb_ensemble(Xtr2, ytr, seeds=(42, 43, 44))
        p_ens = _pred_ensemble(ens_models, Xva2)
        cv_rows.append({"fold": fold.name, "model": "HGB_ensem3", **evaluate(yva, p_ens)})
        oof_ens_all.append(p_ens)

        if HAS_LGB:
            try:
                m_lgb = LogLGB().fit(Xtr2, ytr)
                p_lgb = m_lgb.predict(Xva2)
                cv_rows.append({"fold": fold.name, "model": "LogLGB", **evaluate(yva, p_lgb)})
                oof_lgb_all.append(p_lgb)
            except Exception as e:
                oof_lgb_all.append(np.full_like(yva, np.nan, dtype=float))
        else:
            oof_lgb_all.append(np.full_like(yva, np.nan, dtype=float))

        oof_y_all.append(yva)

        if save_oof:
            oof = vac[[config.ID_COL, config.DATE_COL, "equipment", "distance"]].copy()
            oof["y_true"] = yva
            oof["pred_logridge"] = p_ridge
            oof["pred_loghgb"] = p_hgb
            oof["pred_hgb_ensem3"] = p_ens
            if HAS_LGB and len(oof_lgb_all) and not np.all(np.isnan(oof_lgb_all[-1])):
                oof["pred_loglgb"] = oof_lgb_all[-1]
            oof["fold"] = fold.name
            oof_frames.append(oof)

    oof_r = np.concatenate(oof_ridge_all)
    oof_e = np.concatenate(oof_ens_all)
    oof_y = np.concatenate(oof_y_all)
    # candidates: blend ridge+ens
    best_name = "ridge_ens"
    best_w = 0.3
    best_mae = float("inf")
    # search ridge + ens
    for w in np.linspace(0.0, 1.0, 21):
        pred = w * oof_r + (1.0 - w) * oof_e
        mae = float(np.mean(np.abs(oof_y - pred)))
        if mae < best_mae:
            best_mae = mae
            best_w = float(w)
            best_name = "ridge_ens"
    oof_blend_best = best_w * oof_r + (1.0 - best_w) * oof_e

    # if LGB available, also try ridge+lgb
    if HAS_LGB and any(not np.all(np.isnan(a)) for a in oof_lgb_all):
        oof_l = np.concatenate([a if not np.all(np.isnan(a)) else oof_e for a in oof_lgb_all])
        for w in np.linspace(0.0, 1.0, 21):
            pred = w * oof_r + (1.0 - w) * oof_l
            mae = float(np.mean(np.abs(oof_y - pred)))
            if mae < best_mae:
                best_mae = mae
                best_w = float(w)
                best_name = "ridge_lgb"
                oof_blend_best = pred
        # also try lgb+ens
        for w in np.linspace(0.0, 1.0, 21):
            pred = w * oof_l + (1.0 - w) * oof_e
            mae = float(np.mean(np.abs(oof_y - pred)))
            if mae < best_mae:
                best_mae = mae
                best_w = float(w)
                best_name = "lgb_ens"
                oof_blend_best = pred

    bias = float(np.mean(oof_y - oof_blend_best))
    cv_rows.append({
        "fold": "OOF_all",
        "model": f"BestBlend_{best_name}_w={best_w:.2f}_bias={bias:.2f}",
        "mae": best_mae,
        "rmse": float(np.sqrt(np.mean((oof_y - oof_blend_best) ** 2))),
        "mape": float(np.mean(np.abs((oof_y - oof_blend_best) / np.clip(oof_y, 1e-9, None))) * 100.0),
        "r2": float(1 - np.sum((oof_y - oof_blend_best) ** 2) / np.sum((oof_y - np.mean(oof_y)) ** 2)),
    })

    cv_df = pd.DataFrame(cv_rows)
    lines = ["# Model Comparison (temporal CV + OOF blend search)", "", f"Best OOF: {best_name}, w={best_w:.2f}, bias={bias:.2f}, HAS_LGB={HAS_LGB}", "", "| " + " | ".join(cv_df.columns) + " |", "| " + " | ".join(["---"] * len(cv_df.columns)) + " |"]
    for _, r in cv_df.iterrows():
        lines.append("| " + " | ".join([str(v) for v in r.values]) + " |")
    (config.PATHS.reports_dir / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")

    if save_oof and oof_frames:
        oof_all = pd.concat(oof_frames, ignore_index=True)
        if best_name == "ridge_ens":
            oof_all["pred_blend_best"] = best_w * oof_all["pred_logridge"].values + (1.0 - best_w) * oof_all["pred_hgb_ensem3"].values
        elif best_name == "ridge_lgb" and "pred_loglgb" in oof_all.columns:
            oof_all["pred_blend_best"] = best_w * oof_all["pred_logridge"].values + (1.0 - best_w) * oof_all["pred_loglgb"].values
        elif best_name == "lgb_ens" and "pred_loglgb" in oof_all.columns:
            oof_all["pred_blend_best"] = best_w * oof_all["pred_loglgb"].values + (1.0 - best_w) * oof_all["pred_hgb_ensem3"].values
        else:
            oof_all["pred_blend_best"] = oof_all.get("pred_hgb_ensem3", oof_all["pred_logridge"]).values
        oof_all["pred_blend_best_biascorr"] = oof_all["pred_blend_best"].values + bias
        oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"
        oof_path.parent.mkdir(parents=True, exist_ok=True)
        oof_all.to_csv(oof_path, index=False)

    # Final fit
    cleaner = Cleaner().fit(df)
    dfc = cleaner.transform(df)
    fb = FeatureBuilder().fit(dfc)
    X_all = fb.transform(dfc)
    feat_cols = [c for c in X_all.columns if np.issubdtype(X_all[c].dtype, np.number)]
    X_all2 = X_all[feat_cols].fillna(0.0).values
    y_all = dfc[config.TARGET_COL].astype(float).values

    final_ridge = LogRidge(alpha=1.0).fit(X_all2, y_all)
    from sklearn.ensemble import HistGradientBoostingRegressor
    final_ens = []
    for s in (42, 43, 44):
        y_log = np.log1p(np.clip(np.asarray(y_all, dtype=float), 0, None))
        est = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=300, random_state=s)
        est.fit(X_all2, y_log)
        m = LogHGB(); m.model = est
        final_ens.append(m)
    final_lgb = None
    if HAS_LGB:
        try:
            final_lgb = LogLGB().fit(X_all2, y_all)
        except Exception:
            final_lgb = None

    artifacts = {
        "cleaner": cleaner,
        "feature_builder": fb,
        "model_ridge": final_ridge,
        "model_hgb_ensemble": final_ens,
        "model_lgb": final_lgb,
        "model": final_ens[0],
        "feat_cols": feat_cols,
        "kind": f"blend_{best_name}_w{best_w:.2f}_bias{bias:.2f}",
        "best_name": best_name,
        "best_w": best_w,
        "bias_correction": bias,
        "has_lgb": HAS_LGB,
    }
    out_dir = config.PATHS.root / "artifacts"
    out_dir.mkdir(exist_ok=True)
    joblib.dump(artifacts, out_dir / "model_artifacts.joblib")

    # Predict validation
    val = load_validation()
    valc = cleaner.transform(val)
    Xv = fb.transform(valc)[feat_cols].fillna(0.0).values
    pred_r = final_ridge.predict(Xv)
    pred_e = _pred_ensemble(final_ens, Xv)
    if best_name == "ridge_ens":
        preds = best_w * pred_r + (1.0 - best_w) * pred_e
    elif best_name == "ridge_lgb" and final_lgb is not None:
        preds = best_w * pred_r + (1.0 - best_w) * final_lgb.predict(Xv)
    elif best_name == "lgb_ens" and final_lgb is not None:
        preds = best_w * final_lgb.predict(Xv) + (1.0 - best_w) * pred_e
    else:
        preds = pred_e
    preds = np.clip(preds + bias, 0.01, None)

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

    return {"cv_rows": len(cv_rows), "n_val": len(sub), "oof_saved": save_oof, "best_name": best_name, "best_w": best_w, "bias": bias}
