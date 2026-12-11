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


def run_e6_raw_mae() -> str:
    df = load_train().copy()
    folds = temporal_folds(df, date_col=config.DATE_COL, gap_days=7)
    rows = []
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

        # raw-target HGB (no log)
        m = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=200, random_state=42)
        m.fit(Xtr2, ytr)
        p = np.clip(m.predict(Xva2), 0.01, None)
        e = evaluate(yva, p)
        rows.append({"fold": fold.name, **e})

    out = pd.DataFrame(rows)
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "e6_raw_mae_cv.csv", index=False)
    summary = {"model": "HGB on raw posted_rate (no log1p), max_iter=200", "mean_mae": float(out["mae"].mean()) if len(out) else None, "mean_rmse": float(out["rmse"].mean()) if len(out) else None}
    (out_dir / "e6_raw_mae_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "e6_raw_mae.md").write_text(
        f"# E6 raw-target HGB experiment\n\n{json.dumps(summary, indent=2)}\n\nArtifacts: `reports/e6_raw_mae_cv.csv`, `reports/e6_raw_mae_summary.json`.\n",
        encoding="utf-8",
    )
    return str(out_dir / "e6_raw_mae.md")


if __name__ == "__main__":
    print(run_e6_raw_mae())
