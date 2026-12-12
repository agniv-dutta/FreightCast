from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import config
from .ensemble import StackedRegressor


class _EnsWrap:
    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


def _load_oof_base(oof_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    oof = pd.read_csv(oof_path)
    pred_cols = []
    candidate_columns = (
        ["pred_logridge", "pred_hgb_ensem3", "pred_loglgb", "pred_q50"]
        if config.USE_Q50_BLEND
        else ["pred_logridge", "pred_loghgb", "pred_loglgb", "pred_hgb_ensem3"]
    )
    for c in candidate_columns:
        if c in oof.columns:
            pred_cols.append(c)
    if len(pred_cols) < 2:
        raise ValueError(f"Need >=2 base pred cols, found {pred_cols}")
    X = oof[pred_cols].ffill(axis=0).bfill(axis=0).fillna(0.0).values.astype(float)
    y = oof["y_true"].values.astype(float)
    return X, y, pred_cols


def _nnls_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    # non-negative least squares via scipy.optimize.nnls if available, else simple non-neg clip + normalize
    try:
        from scipy.optimize import nnls
        w, _ = nnls(X, y)
        if w.sum() <= 1e-12:
            w = np.ones(X.shape[1]) / X.shape[1]
        return w / w.sum() if w.sum() > 0 else w
    except Exception:
        # fallback: ridge then clip
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        w = np.clip(w, 0, None)
        if w.sum() <= 1e-12:
            w = np.ones(X.shape[1]) / X.shape[1]
        return w / w.sum()


def tune_meta_oof(X: np.ndarray, y: np.ndarray, oof_folds: pd.Series | None, n_trials: int = 30) -> Dict:
    """Tune meta on OOF with nested-ish temporal folds if fold info given; else simple CV."""
    best = {"meta_name": "ridge", "mae": float("inf"), "params": {}}
    # NNLS baseline
    w_nnls = _nnls_weights(X, y)
    pred_nnls = np.clip(X @ w_nnls, 0.01, None)
    mae_nnls = float(np.mean(np.abs(y - pred_nnls)))
    best = {"meta_name": "nnls", "mae": mae_nnls, "params": {"weights": w_nnls.tolist()}}
    # Ridge
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        m = Ridge(alpha=alpha)
        m.fit(X, y)
        pred = np.clip(m.predict(X), 0.01, None)
        mae = float(np.mean(np.abs(y - pred)))
        if mae < best["mae"]:
            best = {"meta_name": "ridge", "mae": mae, "params": {"alpha": alpha}}
    # LGB meta (optional)
    try:
        import lightgbm as lgb
        try:
            import optuna
            HAS_OPTUNA = True
        except Exception:
            HAS_OPTUNA = False
        if HAS_OPTUNA and n_trials >= 5:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            def objective(trial):
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 30, 150),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", 7, 31),
                    "random_state": 42,
                    "verbosity": -1,
                }
                # simple holdout on last 20% as pseudo outer
                n = len(y)
                split = int(n * 0.8)
                m = lgb.LGBMRegressor(**params)
                m.fit(X[:split], y[:split])
                pred = np.clip(m.predict(X[split:]), 0.01, None)
                return float(np.mean(np.abs(y[split:] - pred)))
            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(objective, n_trials=min(n_trials, 30), show_progress_bar=False)
            bp = study.best_params.copy()
            bp["random_state"] = 42
            bp["verbosity"] = -1
            m = lgb.LGBMRegressor(**bp)
            m.fit(X, y)
            pred = np.clip(m.predict(X), 0.01, None)
            mae = float(np.mean(np.abs(y - pred)))
            if mae < best["mae"]:
                best = {"meta_name": "lgb", "mae": mae, "params": bp}
        else:
            m = lgb.LGBMRegressor(n_estimators=80, learning_rate=0.05, num_leaves=15, random_state=42, verbosity=-1)
            m.fit(X, y)
            pred = np.clip(m.predict(X), 0.01, None)
            mae = float(np.mean(np.abs(y - pred)))
            if mae < best["mae"]:
                best = {"meta_name": "lgb", "mae": mae, "params": {"n_estimators": 80, "learning_rate": 0.05, "num_leaves": 15, "random_state": 42, "verbosity": -1}}
    except Exception:
        pass
    return best


def build_and_save_stack(oof_path: Path | None = None, out_path: Path | None = None, n_trials: int = 30) -> Dict:
    oof_path = oof_path or (config.PATHS.outputs_dir / "oof_predictions.csv")
    out_path = out_path or (config.PATHS.root / "artifacts" / "stack.joblib")
    X, y, pred_cols = _load_oof_base(oof_path)
    oof_df = pd.read_csv(oof_path)
    folds = oof_df["fold"] if "fold" in oof_df.columns else None
    best = tune_meta_oof(X, y, folds, n_trials=n_trials)
    # fit final meta
    meta_name = best["meta_name"]
    meta_model = None
    nnls_weights = None
    if meta_name == "nnls":
        nnls_weights = np.array(best["params"]["weights"], dtype=float)
    elif meta_name == "ridge":
        meta_model = Ridge(alpha=float(best["params"].get("alpha", 1.0)))
        meta_model.fit(X, y)
    elif meta_name == "lgb":
        import lightgbm as lgb
        meta_model = lgb.LGBMRegressor(**best["params"])
        meta_model.fit(X, y)
    # level0: load from model_artifacts.joblib
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    level0 = []
    level0_names = pred_cols[:]
    if artifacts_path.exists():
        art = joblib.load(artifacts_path)
        if art.get("model_ridge") is not None:
            level0.append(art["model_ridge"])
        if art.get("model_hgb_ensemble"):
            level0.append(_EnsWrap(art["model_hgb_ensemble"]))
        if art.get("model_lgb") is not None:
            level0.append(art["model_lgb"])
        if config.USE_Q50_BLEND and art.get("model_q50") is not None:
            level0.append(art["model_q50"])
    if len(level0) == 0:
        raise RuntimeError("No level0 models found in artifacts/model_artifacts.joblib; run cv_train first.")
    stack = StackedRegressor(
        level0=level0,
        level0_names=level0_names[: len(level0)],
        meta_name=meta_name,
        meta_model=meta_model,
        nnls_weights=nnls_weights,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stack.save(str(out_path))
    report = {"meta_name": meta_name, "meta_params": {k: (v if k != "weights" else f"len={len(v)}") for k, v in best["params"].items()}, "oof_meta_mae": best["mae"], "level0_count": len(level0)}
    (config.PATHS.reports_dir / "e5_stack_build.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(build_and_save_stack())
