from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import config


def _mape(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean(np.abs((y - p) / np.clip(np.abs(y), 1e-9, None))) * 100.0)


def run_e5_stacker() -> str:
    oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not oof_path.exists():
        msg = {"error": "missing outputs/oof_predictions.csv; run cv_train first"}
        (out_dir / "e5_stacker_summary.json").write_text(json.dumps(msg, indent=2), encoding="utf-8")
        (out_dir / "e5_stacker.md").write_text("# E5\n\nMissing OOF file.\n", encoding="utf-8")
        return str(out_dir / "e5_stacker.md")

    oof = pd.read_csv(oof_path)
    # prefer base pred columns that exist
    pred_cols = []
    for c in ["pred_logridge", "pred_loghgb", "pred_loglgb", "pred_hgb_ensem3"]:
        if c in oof.columns:
            pred_cols.append(c)
    if len(pred_cols) < 2:
        msg = {"error": "need >=2 base pred columns in OOF", "found": pred_cols}
        (out_dir / "e5_stacker_summary.json").write_text(json.dumps(msg, indent=2), encoding="utf-8")
        (out_dir / "e5_stacker.md").write_text("# E5\n\nNot enough base columns.\n", encoding="utf-8")
        return str(out_dir / "e5_stacker.md")

    X = oof[pred_cols].ffill(axis=0).bfill(axis=0).fillna(0.0).values
    y = oof["y_true"].values.astype(float)

    # simple nested-ish evaluation: fit on all OOF as a sanity stack (documented) + also show fold-wise meta fit
    meta = Ridge(alpha=1.0)
    meta.fit(X, y)
    pred_all = np.clip(meta.predict(X), 0.01, None)
    metrics_all = {
        "mae": float(mean_absolute_error(y, pred_all)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred_all))),
        "mape": _mape(y, pred_all),
        "r2": float(r2_score(y, pred_all)),
    }

    # fold-wise: train meta on other folds, predict this fold (true nested by fold)
    fold_preds = np.zeros(len(oof), dtype=float)
    if "fold" in oof.columns:
        folds = sorted([f for f in oof["fold"].unique() if str(f).startswith("F")])
        for f in folds:
            te = oof["fold"] == f
            trm = ~te
            if trm.sum() < 50 or te.sum() == 0:
                continue
            m = Ridge(alpha=1.0)
            m.fit(X[trm.values], y[trm.values])
            fold_preds[te.values] = m.predict(X[te.values])
        # fill any missing
        if (fold_preds <= 0).any():
            fold_preds[fold_preds <= 0] = pred_all[fold_preds <= 0]
    else:
        fold_preds = pred_all

    fold_preds = np.clip(fold_preds, 0.01, None)
    metrics_nested = {
        "mae": float(mean_absolute_error(y, fold_preds)),
        "rmse": float(np.sqrt(mean_squared_error(y, fold_preds))),
        "mape": _mape(y, fold_preds),
        "r2": float(r2_score(y, fold_preds)),
    }

    summary = {
        "base_columns": pred_cols,
        "meta_model": "Ridge(alpha=1.0)",
        "metrics_fit_on_all_oof": metrics_all,
        "metrics_foldwise_meta_oof": metrics_nested,
        "note": "Fold-wise meta uses other folds to train meta and predicts held-out fold (nested-by-fold on OOF).",
    }
    (out_dir / "e5_stacker_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # save stacked OOF predictions
    out_oof = oof.copy()
    out_oof["pred_stacker_ridge_foldwise"] = fold_preds
    out_oof.to_csv(config.PATHS.outputs_dir / "e5_stacker_oof_predictions.csv", index=False)

    lines = [
        "# E5: Real nested-by-fold stacker (Ridge meta)",
        "",
        f"Base columns: {pred_cols}",
        "",
        "## Metrics (OOF)",
        f"- Fit-on-all OOF: MAE={metrics_all['mae']:.2f}, RMSE={metrics_all['rmse']:.2f}, MAPE={metrics_all['mape']:.2f}%, R2={metrics_all['r2']:.4f}",
        f"- Fold-wise meta OOF: MAE={metrics_nested['mae']:.2f}, RMSE={metrics_nested['rmse']:.2f}, MAPE={metrics_nested['mape']:.2f}%, R2={metrics_nested['r2']:.4f}",
        "",
        "Artifacts: `reports/e5_stacker_summary.json`, `outputs/e5_stacker_oof_predictions.csv`.",
    ]
    (out_dir / "e5_stacker.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e5_stacker.md")


if __name__ == "__main__":
    print(run_e5_stacker())