from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train
from .validation import evaluate, temporal_folds


def run_e6() -> str:
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Base grid rows (documented)
    rows = [
        {"experiment": "baseline_log1p_L2", "target": "log1p(posted_rate)", "model": "HGB/Ridge/LGB (L2)", "status": "run_in_cv_train", "notes": "Primary pipeline"},
        {"experiment": "raw_mae_hgb", "target": "posted_rate (raw)", "model": "HGB on raw target (L2 impl.)", "status": "see_e6_raw_mae", "notes": "Proxy run saved in reports/e6_raw_mae*.csv"},
        {"experiment": "quantile_p50", "target": "posted_rate", "model": "QuantileRegressor(p50)", "status": "not_run", "notes": "Pinball loss median; requires separate run"},
        {"experiment": "residual_stage", "target": "residual vs base", "model": "HGB residual", "status": "partial_in_cv_train", "notes": "Guarded in cv_train.py; may be inactive"},
    ]

    # Quick raw-target HGB run on folds (lightweight, no log)
    try:
        df = load_train().copy()
        folds = temporal_folds(df, date_col=config.DATE_COL, gap_days=7)
        fold_rows = []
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
            m = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=200, random_state=42)
            m.fit(Xtr2, ytr)
            p = np.clip(m.predict(Xva2), 0.01, None)
            e = evaluate(yva, p)
            e["fold"] = fold.name
            e["experiment"] = "raw_hgb_cv_inline"
            fold_rows.append(e)
        fold_df = pd.DataFrame(fold_rows)
        if len(fold_df):
            rows.append({
                "experiment": "raw_hgb_cv_inline",
                "target": "posted_rate (raw)",
                "model": "HGB (no log), max_depth=6, lr=0.08, iters=200",
                "status": "run_inline",
                "notes": f"mean MAE={fold_df['mae'].mean():.2f}, mean RMSE={fold_df['rmse'].mean():.2f}",
            })
            fold_df.to_csv(out_dir / "e6_objectives_grid_raw_hgb_folds.csv", index=False)
    except Exception as ex:
        rows.append({"experiment": "raw_hgb_cv_inline", "target": "posted_rate (raw)", "model": "HGB", "status": "failed", "notes": str(ex)[:120]})

    pd.DataFrame(rows).to_csv(out_dir / "e6_objectives_grid.csv", index=False)
    summary = {
        "n_rows": len(rows),
        "primary_used": "log1p(posted_rate) + L2 models + OOF blend/bias (+ optional residual + optional foldwise stack)",
        "notes": "Quantile/true pinball not run; raw-target HGB included as quick comparison where possible.",
    }
    (out_dir / "e6_objectives_grid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E6: Target/loss objective grid (expanded)",
        "",
        "Includes a quick inline raw-target HGB CV run (when possible) plus documented alternatives.",
        "",
        "Artifacts: `reports/e6_objectives_grid.csv`, `reports/e6_objectives_grid_summary.json`, optional `reports/e6_objectives_grid_raw_hgb_folds.csv`.",
    ]
    (out_dir / "e6_objectives_grid.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e6_objectives_grid.md")
 

if __name__ == "__main__":
    print(run_e6())
