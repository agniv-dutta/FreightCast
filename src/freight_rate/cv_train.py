from __future__ import annotations

import json
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train, load_validation, load_template
from .models_sklearn import LogHGB, LogLGB, LogRidge
from . import tracking
from .validation import evaluate, temporal_folds

try:
    import lightgbm as lgb

    HAS_LGB = True
except Exception:
    HAS_LGB = False

try:
    import optuna

    HAS_OPTUNA = True
except Exception:
    HAS_OPTUNA = False


def _tune_hgb_optuna(
    Xtr, ytr, Xva, yva, n_trials: int = 10, mlflow=None, fold_name: str = "F1"
) -> dict:
    if not HAS_OPTUNA:
        return {"max_depth": 6, "learning_rate": 0.08, "max_iter": 250}
    from sklearn.ensemble import HistGradientBoostingRegressor

    ytr_log = np.log1p(np.clip(np.asarray(ytr, dtype=float), 0, None))

    def objective(trial):
        depth = trial.suggest_int("max_depth", 3, 10)
        lr = trial.suggest_float("learning_rate", 0.02, 0.15, log=True)
        mi = trial.suggest_int("max_iter", 120, 350)
        est = HistGradientBoostingRegressor(max_depth=depth, learning_rate=lr, max_iter=mi, random_state=42)
        est.fit(Xtr, ytr_log)
        pred = np.clip(np.expm1(est.predict(Xva)), 0.01, None)
        mae = float(np.mean(np.abs(yva - pred)))
        return mae

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    callbacks = (
        [tracking.log_optuna_trial_callback(mlflow, fold_name, "hgb")]
        if mlflow is not None
        else None
    )
    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=False,
        callbacks=callbacks,
    )
    best = study.best_params.copy()
    best["max_iter"] = int(best.get("max_iter", 250))
    best["max_depth"] = int(best.get("max_depth", 6))
    best["learning_rate"] = float(best.get("learning_rate", 0.08))
    best["random_state"] = 42
    return best


def _tune_lgb_optuna(
    Xtr, ytr, Xva, yva, n_trials: int = 10, mlflow=None, fold_name: str = "F1"
) -> dict:
    if not HAS_OPTUNA or not HAS_LGB:
        return {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42, "verbosity": -1}
    ytr_log = np.log1p(np.clip(np.asarray(ytr, dtype=float), 0, None))

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": 42,
            "verbosity": -1,
        }
        est = lgb.LGBMRegressor(**params)
        est.fit(Xtr, ytr_log)
        pred = np.clip(np.expm1(est.predict(Xva)), 0.01, None)
        mae = float(np.mean(np.abs(yva - pred)))
        return mae

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    callbacks = (
        [tracking.log_optuna_trial_callback(mlflow, fold_name, "lightgbm")]
        if mlflow is not None
        else None
    )
    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=False,
        callbacks=callbacks,
    )
    best = study.best_params.copy()
    best["random_state"] = 42
    best["verbosity"] = -1
    return best


def _fit_hgb_ensemble(X, y, seeds=(42, 43, 44), hgb_params: dict | None = None, sample_weight=None):
    models = []
    for s in seeds:
        from sklearn.ensemble import HistGradientBoostingRegressor

        y_log = np.log1p(np.clip(np.asarray(y, dtype=float), 0, None))
        p = dict(hgb_params or {"max_depth": 6, "learning_rate": 0.08, "max_iter": 250})
        p["random_state"] = s
        est = HistGradientBoostingRegressor(**p)
        try:
            est.fit(X, y_log, sample_weight=sample_weight)
        except TypeError:
            est.fit(X, y_log)
        m = LogHGB()
        m.model = est
        models.append(m)
    return models


def _pred_ensemble(models, X):
    preds = [m.predict(X) for m in models]
    return np.mean(np.vstack(preds), axis=0)


def _nnls_blend_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy.optimize import nnls

    weights, _ = nnls(X, y)
    if weights.sum() <= 1e-12:
        return np.full(X.shape[1], 1.0 / X.shape[1])
    return weights / weights.sum()


def _run_cv_and_train_final(
    save_oof: bool = True,
    optuna_trials: int = 8,
    use_decay_weights: bool = True,
    decay_half_life_days: int = 60,
    mlflow=None,
) -> Dict:
    df = load_train().copy()
    if use_decay_weights and "date" in df.columns:
        df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
        maxd = df[config.DATE_COL].max()
        df["w_decay"] = (0.5 ** ((maxd - df[config.DATE_COL]).dt.days / float(decay_half_life_days))).clip(lower=0.01)
    else:
        df["w_decay"] = 1.0
    folds = temporal_folds(df, date_col=config.DATE_COL, gap_days=7)

    cv_rows: List[Dict] = []
    oof_frames: List[pd.DataFrame] = []
    oof_ridge_all, oof_hgb_all, oof_ens_all, oof_lgb_all, oof_q50_all, oof_y_all = [], [], [], [], [], []
    oof_feat_rows: list[dict] = []
    tuned_hgb_params = {"max_depth": 6, "learning_rate": 0.08, "max_iter": 250, "random_state": 42}
    tuned_lgb_params = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42, "verbosity": -1}

    for fold in folds:
        tr = df.iloc[fold.train_idx].copy()
        va = df.iloc[fold.valid_idx].copy()
        if len(va) == 0:
            continue
        tracking.start_fold_run(mlflow, fold)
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
        wtr = None
        if "w_decay" in tr.columns:
            wtr = tr.loc[trc.index, "w_decay"].values

        m_ridge = LogRidge(alpha=1.0).fit(Xtr2, ytr)
        p_ridge = m_ridge.predict(Xva2)
        cv_rows.append({"fold": fold.name, "model": "LogRidge", **evaluate(yva, p_ridge)})
        oof_ridge_all.append(p_ridge)

        # Optuna tune on first fold only (to save time), reuse params
        if fold.name == folds[0].name and HAS_OPTUNA:
            tuned_hgb_params = _tune_hgb_optuna(
                Xtr2, ytr, Xva2, yva, n_trials=optuna_trials,
                mlflow=mlflow, fold_name=fold.name,
            )
        m_hgb = LogHGB(max_depth=int(tuned_hgb_params.get("max_depth", 6)), learning_rate=float(tuned_hgb_params.get("learning_rate", 0.08)), max_iter=int(tuned_hgb_params.get("max_iter", 250)))
        try:
            m_hgb.fit(Xtr2, ytr, sample_weight=wtr)  # type: ignore[arg-type]
        except TypeError:
            m_hgb.fit(Xtr2, ytr)
        p_hgb = m_hgb.predict(Xva2)
        cv_rows.append({"fold": fold.name, "model": "LogHGB(tuned)", **evaluate(yva, p_hgb)})
        oof_hgb_all.append(p_hgb)

        ens_models = _fit_hgb_ensemble(Xtr2, ytr, seeds=(42, 43, 44), hgb_params={k: v for k, v in tuned_hgb_params.items() if k != "random_state"}, sample_weight=wtr)
        p_ens = _pred_ensemble(ens_models, Xva2)
        cv_rows.append({"fold": fold.name, "model": "HGB_ensem3(tuned)", **evaluate(yva, p_ens)})
        oof_ens_all.append(p_ens)

        if HAS_LGB:
            try:
                if fold.name == folds[0].name and HAS_OPTUNA:
                    tuned_lgb_params = _tune_lgb_optuna(
                        Xtr2, ytr, Xva2, yva, n_trials=optuna_trials,
                        mlflow=mlflow, fold_name=fold.name,
                    )
                m_lgb = LogLGB(params={k: v for k, v in tuned_lgb_params.items()}).fit(Xtr2, ytr)
                p_lgb = m_lgb.predict(Xva2)
                cv_rows.append({"fold": fold.name, "model": "LogLGB(tuned)", **evaluate(yva, p_lgb)})
                oof_lgb_all.append(p_lgb)
            except Exception:
                oof_lgb_all.append(np.full_like(yva, np.nan, dtype=float))
        else:
            oof_lgb_all.append(np.full_like(yva, np.nan, dtype=float))

        p_q50 = None
        if config.USE_Q50_BLEND:
            from .e6_quantiles import _fit_catboost_quantiles

            q50_model = _fit_catboost_quantiles(Xtr2, ytr, alphas=(0.5,))[0.5]
            p_q50 = np.clip(np.asarray(q50_model.predict(Xva2), dtype=float), 0.01, None)
            oof_q50_all.append(p_q50)

        oof_y_all.append(yva)

        if save_oof:
            oof = vac[[config.ID_COL, config.DATE_COL, "equipment", "distance"]].copy()
            oof["y_true"] = yva
            oof["pred_logridge"] = p_ridge
            oof["pred_loghgb"] = p_hgb
            oof["pred_hgb_ensem3"] = p_ens
            if HAS_LGB and len(oof_lgb_all) and not np.all(np.isnan(oof_lgb_all[-1])):
                oof["pred_loglgb"] = oof_lgb_all[-1]
            if p_q50 is not None:
                oof["pred_q50"] = p_q50
            oof["fold"] = fold.name
            oof_frames.append(oof)
        tracking.finish_fold_run(mlflow, fold, cv_rows)

    oof_r = np.concatenate(oof_ridge_all)
    oof_e = np.concatenate(oof_ens_all)
    oof_y = np.concatenate(oof_y_all)
    best_name = "ridge_ens"
    best_w = 0.3
    best_mae = float("inf")
    for w in np.linspace(0.0, 1.0, 21):
        pred = w * oof_r + (1.0 - w) * oof_e
        mae = float(np.mean(np.abs(oof_y - pred)))
        if mae < best_mae:
            best_mae = mae
            best_w = float(w)
            best_name = "ridge_ens"
    oof_blend_best = best_w * oof_r + (1.0 - best_w) * oof_e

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
        for w in np.linspace(0.0, 1.0, 21):
            pred = w * oof_l + (1.0 - w) * oof_e
            mae = float(np.mean(np.abs(oof_y - pred)))
            if mae < best_mae:
                best_mae = mae
                best_w = float(w)
                best_name = "lgb_ens"
                oof_blend_best = pred

    # Optional: fold-wise Ridge stacker on base OOF preds
    try:
        from sklearn.linear_model import Ridge as _RidgeStack
        _oof_df_stack = pd.concat(oof_frames, ignore_index=True) if oof_frames else None
        if _oof_df_stack is not None and {"pred_logridge", "pred_hgb_ensem3"}.issubset(_oof_df_stack.columns):
            _stack_cols = [c for c in ["pred_logridge", "pred_loghgb", "pred_loglgb", "pred_hgb_ensem3"] if c in _oof_df_stack.columns]
            if len(_stack_cols) >= 2:
                _Xs = _oof_df_stack[_stack_cols].ffill(axis=0).bfill(axis=0).fillna(0.0).values
                _ys = _oof_df_stack["y_true"].values.astype(float)
                _pred_stack = np.zeros(len(_oof_df_stack), dtype=float)
                if "fold" in _oof_df_stack.columns:
                    for _fn in sorted([f for f in _oof_df_stack["fold"].unique() if str(f).startswith("F")]):
                        _te = (_oof_df_stack["fold"].values == _fn)
                        _trm = ~_te
                        if _trm.sum() < 50 or _te.sum() == 0:
                            continue
                        _ms = _RidgeStack(alpha=1.0)
                        _ms.fit(_Xs[_trm], _ys[_trm])
                        _pred_stack[_te] = _ms.predict(_Xs[_te])
                    if (_pred_stack <= 0).any():
                        _pred_stack[_pred_stack <= 0] = oof_blend_best[_pred_stack <= 0]
                else:
                    _ms = _RidgeStack(alpha=1.0)
                    _ms.fit(_Xs, _ys)
                    _pred_stack = _ms.predict(_Xs)
                _pred_stack = np.clip(_pred_stack, 0.01, None)
                _mae_stack = float(np.mean(np.abs(_ys - _pred_stack)))
                if _mae_stack + 1e-9 < best_mae:
                    best_mae = _mae_stack
                    best_name = "stack_ridge_foldwise"
                    best_w = 0.0
                    oof_blend_best = _pred_stack.copy()
    except Exception:
        pass

    q50_blend_columns: list[str] = []
    q50_blend_weights = None
    if config.USE_Q50_BLEND:
        if not oof_q50_all:
            raise RuntimeError("Q50 blend is enabled but no quantile OOF predictions were produced")
        q50_blend_columns = ["ridge", "hgb_ensem3"]
        q50_parts = [oof_r, oof_e]
        if HAS_LGB and any(not np.all(np.isnan(values)) for values in oof_lgb_all):
            oof_l = np.concatenate(
                [values if not np.all(np.isnan(values)) else ensemble
                 for values, ensemble in zip(oof_lgb_all, oof_ens_all)]
            )
            q50_blend_columns.append("lgb")
            q50_parts.append(oof_l)
        q50_blend_columns.append("q50")
        q50_parts.append(np.concatenate(oof_q50_all))
        q50_matrix = np.column_stack(q50_parts)
        q50_blend_weights = _nnls_blend_weights(q50_matrix, oof_y)
        oof_blend_best = np.clip(q50_matrix @ q50_blend_weights, 0.01, None)
        best_mae = float(np.mean(np.abs(oof_y - oof_blend_best)))
        best_name = "nnls_q50"
        best_w = 0.0

    bias = float(np.mean(oof_y - oof_blend_best))
    # Residual stage (optional): predict residual = y - oof_blend_best using simple features from OOF frames
    residual_model = None
    use_residual = False
    if save_oof and oof_frames:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
            oof_all_tmp = pd.concat(oof_frames, ignore_index=True)
            # reconstruct base blend per row
            if best_name == "nnls_q50":
                blend_prediction_columns = {
                    "ridge": "pred_logridge",
                    "hgb_ensem3": "pred_hgb_ensem3",
                    "lgb": "pred_loglgb",
                    "q50": "pred_q50",
                }
                base_oof = np.zeros(len(oof_all_tmp), dtype=float)
                for index, name in enumerate(q50_blend_columns):
                    column = blend_prediction_columns[name]
                    if name == "lgb":
                        values = (
                            oof_all_tmp[column].fillna(
                                oof_all_tmp["pred_hgb_ensem3"]
                            ).values
                            if column in oof_all_tmp.columns
                            else oof_all_tmp["pred_hgb_ensem3"].values
                        )
                    else:
                        values = oof_all_tmp[column].values
                    base_oof += q50_blend_weights[index] * values
            elif best_name == "ridge_ens":
                base_oof = best_w * oof_all_tmp["pred_logridge"].values + (1.0 - best_w) * oof_all_tmp["pred_hgb_ensem3"].values
            elif best_name == "ridge_lgb" and "pred_loglgb" in oof_all_tmp.columns:
                base_oof = best_w * oof_all_tmp["pred_logridge"].values + (1.0 - best_w) * oof_all_tmp["pred_loglgb"].values
            elif best_name == "lgb_ens" and "pred_loglgb" in oof_all_tmp.columns:
                base_oof = best_w * oof_all_tmp["pred_loglgb"].values + (1.0 - best_w) * oof_all_tmp["pred_hgb_ensem3"].values
            else:
                base_oof = oof_all_tmp.get("pred_hgb_ensem3", oof_all_tmp["pred_logridge"]).values
            resid = oof_all_tmp["y_true"].values.astype(float) - base_oof.astype(float)
            Xr = pd.DataFrame({
                "base": base_oof,
                "dist": oof_all_tmp["distance"].fillna(0.0).astype(float).values,
            })
            if "equipment" in oof_all_tmp.columns:
                for eq in ["Dry Van", "Reefer", "Flatbed"]:
                    Xr[f"eq_{eq}"] = (oof_all_tmp["equipment"].astype(str) == eq).astype(float).values
            rm = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.1, max_iter=80, random_state=42)
            rm.fit(Xr.values, resid)
            resid_pred = rm.predict(Xr.values)
            pred2 = base_oof + resid_pred
            mae2 = float(np.mean(np.abs(oof_all_tmp["y_true"].values.astype(float) - pred2)))
            if mae2 + 1e-6 < best_mae:  # small improvement threshold
                residual_model = rm
                use_residual = True
                best_mae = mae2
                oof_blend_best = pred2
        except Exception:
            residual_model = None
            use_residual = False

    cv_rows.append({
        "fold": "OOF_all",
        "model": f"BestBlend_{best_name}_w={best_w:.2f}_bias={bias:.2f}{'+resid' if use_residual else ''}",
        "mae": best_mae,
        "rmse": float(np.sqrt(np.mean((oof_y - oof_blend_best) ** 2))),
        "mape": float(np.mean(np.abs((oof_y - oof_blend_best) / np.clip(oof_y, 1e-9, None))) * 100.0),
        "r2": float(1 - np.sum((oof_y - oof_blend_best) ** 2) / np.sum((oof_y - np.mean(oof_y)) ** 2)),
    })

    cv_df = pd.DataFrame(cv_rows)
    lines = [
        "# Model Comparison (temporal CV + Optuna-tuned HGB/LGB + OOF blend search)",
        "",
        f"Best OOF: {best_name}, w={best_w:.2f}, bias={bias:.2f}, HAS_LGB={HAS_LGB}, HAS_OPTUNA={HAS_OPTUNA}, optuna_trials={optuna_trials}",
        f"Tuned HGB params (from fold1 search): {tuned_hgb_params}",
        f"Tuned LGB params (from fold1 search): {tuned_lgb_params}",
        "",
        "| " + " | ".join(cv_df.columns) + " |",
        "| " + " | ".join(["---"] * len(cv_df.columns)) + " |",
    ]
    for _, r in cv_df.iterrows():
        lines.append("| " + " | ".join([str(v) for v in r.values]) + " |")
    (config.PATHS.reports_dir / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    (config.PATHS.artifacts_dir if hasattr(config.PATHS, "artifacts_dir") else (config.PATHS.root / "artifacts")).mkdir(parents=True, exist_ok=True)
    (config.PATHS.root / "artifacts" / "tuned_params.json").write_text(json.dumps({"hgb": tuned_hgb_params, "lgb": tuned_lgb_params, "optuna_trials": optuna_trials}, indent=2), encoding="utf-8")

    if save_oof and oof_frames:
        oof_all = pd.concat(oof_frames, ignore_index=True)
        if best_name == "nnls_q50":
            prediction_columns = {
                "ridge": "pred_logridge",
                "hgb_ensem3": "pred_hgb_ensem3",
                "lgb": "pred_loglgb",
                "q50": "pred_q50",
            }
            predictions = []
            for name in q50_blend_columns:
                column = prediction_columns[name]
                if name == "lgb":
                    values = (
                        oof_all[column].fillna(oof_all["pred_hgb_ensem3"]).values
                        if column in oof_all.columns
                        else oof_all["pred_hgb_ensem3"].values
                    )
                else:
                    values = oof_all[column].values
                predictions.append(values)
            oof_all["pred_blend_best"] = np.column_stack(predictions) @ q50_blend_weights
        elif best_name == "ridge_ens":
            oof_all["pred_blend_best"] = best_w * oof_all["pred_logridge"].values + (1.0 - best_w) * oof_all["pred_hgb_ensem3"].values
        elif best_name == "ridge_lgb" and "pred_loglgb" in oof_all.columns:
            oof_all["pred_blend_best"] = best_w * oof_all["pred_logridge"].values + (1.0 - best_w) * oof_all["pred_loglgb"].values
        elif best_name == "lgb_ens" and "pred_loglgb" in oof_all.columns:
            oof_all["pred_blend_best"] = best_w * oof_all["pred_loglgb"].values + (1.0 - best_w) * oof_all["pred_hgb_ensem3"].values
        else:
            oof_all["pred_blend_best"] = oof_all.get("pred_hgb_ensem3", oof_all["pred_logridge"]).values
        oof_all["pred_blend_best_biascorr"] = oof_all["pred_blend_best"].values + bias
        if use_residual and residual_model is not None:
            Xr_all = pd.DataFrame({"base": oof_all["pred_blend_best_biascorr"].values, "dist": oof_all["distance"].fillna(0.0).astype(float).values})
            if "equipment" in oof_all.columns:
                for eq in ["Dry Van", "Reefer", "Flatbed"]:
                    Xr_all[f"eq_{eq}"] = (oof_all["equipment"].astype(str) == eq).astype(float).values
            oof_all["pred_final_residcorr"] = np.clip(oof_all["pred_blend_best_biascorr"].values + residual_model.predict(Xr_all.values), 0.01, None)
        oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"
        oof_path.parent.mkdir(parents=True, exist_ok=True)
        oof_all.to_csv(oof_path, index=False)
        oof_all.to_parquet(config.PATHS.outputs_dir / "oof_predictions.parquet", index=False)

    # Final fit
    cleaner = Cleaner().fit(df)
    dfc = cleaner.transform(df)
    fb = FeatureBuilder().fit(dfc)
    X_all = fb.transform(dfc)
    feat_cols = [c for c in X_all.columns if np.issubdtype(X_all[c].dtype, np.number)]
    X_all2 = X_all[feat_cols].fillna(0.0).values
    y_all = dfc[config.TARGET_COL].astype(float).values
    w_all = dfc["w_decay"].values if "w_decay" in dfc.columns else None

    final_ridge = LogRidge(alpha=1.0).fit(X_all2, y_all)
    final_ens = _fit_hgb_ensemble(X_all2, y_all, seeds=(42, 43, 44), hgb_params={k: v for k, v in tuned_hgb_params.items() if k != "random_state"}, sample_weight=w_all)
    final_lgb = None
    if HAS_LGB:
        try:
            fl = LogLGB(params={k: v for k, v in tuned_lgb_params.items()})
            try:
                fl.fit(X_all2, y_all, sample_weight=w_all)  # type: ignore[arg-type]
            except TypeError:
                fl.fit(X_all2, y_all)
            final_lgb = fl
        except Exception:
            final_lgb = None

    artifacts = {
        "cleaner": cleaner,
        "feature_builder": fb,
        "model_ridge": final_ridge,
        "model_hgb_ensemble": final_ens,
        "model_lgb": final_lgb,
        "model_q50": None,
        "model": final_ens[0],
        "feat_cols": feat_cols,
        "kind": f"blend_{best_name}_w{best_w:.2f}_bias{bias:.2f}_optuna{optuna_trials}{'_resid' if use_residual else ''}",
        "best_name": best_name,
        "best_w": best_w,
        "q50_blend_columns": q50_blend_columns,
        "q50_blend_weights": q50_blend_weights,
        "bias_correction": bias,
        "has_lgb": HAS_LGB,
        "has_optuna": HAS_OPTUNA,
        "tuned_hgb_params": tuned_hgb_params,
        "tuned_lgb_params": tuned_lgb_params,
        "residual_model": residual_model if use_residual else None,
        "use_residual": use_residual,
    }
    if config.USE_Q50_BLEND:
        from .e6_quantiles import _fit_catboost_quantiles

        artifacts["model_q50"] = _fit_catboost_quantiles(X_all2, y_all, alphas=(0.5,))[0.5]
    out_dir = config.PATHS.root / "artifacts"
    out_dir.mkdir(exist_ok=True)
    joblib.dump(artifacts, out_dir / "model_artifacts.joblib")

    val = load_validation()
    valc = cleaner.transform(val)
    Xv = fb.transform(valc)[feat_cols].fillna(0.0).values
    pred_r = final_ridge.predict(Xv)
    pred_e = _pred_ensemble(final_ens, Xv)
    if best_name == "nnls_q50":
        base_predictions = {
            "ridge": pred_r,
            "hgb_ensem3": pred_e,
            "lgb": final_lgb.predict(Xv) if final_lgb is not None else pred_e,
            "q50": np.asarray(artifacts["model_q50"].predict(Xv), dtype=float),
        }
        preds = sum(
            q50_blend_weights[index] * base_predictions[column]
            for index, column in enumerate(q50_blend_columns)
        )
    elif best_name == "ridge_ens":
        preds = best_w * pred_r + (1.0 - best_w) * pred_e
    elif best_name == "ridge_lgb" and final_lgb is not None:
        preds = best_w * pred_r + (1.0 - best_w) * final_lgb.predict(Xv)
    elif best_name == "lgb_ens" and final_lgb is not None:
        preds = best_w * final_lgb.predict(Xv) + (1.0 - best_w) * pred_e
    else:
        preds = pred_e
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
    sub["predicted_rate"] = np.round(sub["predicted_rate"].astype(float), 2)
    (config.PATHS.outputs_dir / "validation_predictions.csv").parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(config.PATHS.outputs_dir / "validation_predictions.csv", index=False)

    return {
        "cv_rows": len(cv_rows),
        "n_val": len(sub),
        "oof_saved": save_oof,
        "best_name": best_name,
        "best_w": best_w,
        "bias": bias,
        "oof_best_mae": best_mae,
        "has_optuna": HAS_OPTUNA,
    }


def run_cv_and_train_final(
    save_oof: bool = True,
    optuna_trials: int = 8,
    use_decay_weights: bool = True,
    decay_half_life_days: int = 60,
) -> Dict:
    mlflow = tracking.configure_tracking()
    root = config.PATHS.root
    with mlflow.start_run(run_name="recipe-final_blend") as parent_run:
        mlflow.set_tags({"run.type": "recipe", "recipe": "final_blend"})
        mlflow.log_params(
            {
                "optuna_trials": int(optuna_trials),
                "use_decay_weights": bool(use_decay_weights),
                "decay_half_life_days": int(decay_half_life_days),
                "use_q50_blend": bool(config.USE_Q50_BLEND),
            }
        )
        tracking.log_run_environment(mlflow)
        try:
            result = _run_cv_and_train_final(
                save_oof=save_oof,
                optuna_trials=optuna_trials,
                use_decay_weights=use_decay_weights,
                decay_half_life_days=decay_half_life_days,
                mlflow=mlflow,
            )
            mlflow.log_params(
                {
                    "best_name": result["best_name"],
                    "best_weight": float(result["best_w"]),
                    "bias": float(result["bias"]),
                }
            )
            mlflow.log_metric("oof_best_mae", float(result["oof_best_mae"]))
            tracking.log_training_artifacts(mlflow, root)
            version, run_id = tracking.register_final_model(mlflow, root)
            mlflow.set_tags(
                {
                    "registered_model": tracking.MODEL_NAME,
                    "registered_version": str(version),
                    "registered_alias": tracking.MODEL_ALIAS,
                    "registered_model_run_id": run_id,
                }
            )
            _write_registry_summary(version, run_id)
            _export_mlflow_runs(mlflow, root)
            return result
        except Exception:
            while mlflow.active_run() is not None:
                mlflow.end_run(status="FAILED")
            raise


def _write_registry_summary(version: int, run_id: str) -> None:
    registry_path = config.PATHS.root / "docs" / "mlflow_registry.txt"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        f'Model: "{tracking.MODEL_NAME}"\n'
        f"Version: {version}\n"
        f'Alias: "{tracking.MODEL_ALIAS}"\n'
        f"Run ID: {run_id}\n",
        encoding="utf-8",
    )


def _export_mlflow_runs(mlflow, root) -> None:
    runs = mlflow.search_runs(
        experiment_names=["freightcast"],
        output_format="pandas",
    )
    export_path = root / "reports" / "mlflow_runs_export.csv"
    export_path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(export_path, index=False)


if __name__ == "__main__":
    print(run_cv_and_train_final())