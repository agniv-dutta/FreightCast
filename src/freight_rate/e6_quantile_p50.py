from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train
from .validation import evaluate, temporal_folds


def run_e6_quantile_p50() -> str:
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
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
        m = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_depth=6, learning_rate=0.08, max_iter=200, random_state=42)
        m.fit(Xtr2, ytr)
        p = np.clip(m.predict(Xva2), 0.01, None)
        e = evaluate(yva, p)
        e["fold"] = fold.name
        rows.append(e)
    out = pd.DataFrame(rows)
    out_path = out_dir / "e6_quantile_p50_folds.csv"
    out.to_csv(out_path, index=False)
    summary = {
        "experiment": "quantile_p50_hgb",
        "loss": "quantile",
        "quantile": 0.5,
        "status": "run",
        "mean_mae": float(out["mae"].mean()) if len(out) else None,
        "mean_rmse": float(out["rmse"].mean()) if len(out) else None,
        "mean_mape": float(out["mape"].mean()) if len(out) else None,
        "folds_csv": str(out_path.name),
    }
    (out_dir / "e6_quantile_p50_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E6 quantile p50 (HGB, quantile loss)",
        "",
        f"Mean MAE: {summary['mean_mae']}",
        f"Mean RMSE: {summary['mean_rmse']}",
        "",
        "Artifacts: `reports/e6_quantile_p50_folds.csv`, `reports/e6_quantile_p50_summary.json`.",
    ]
    (out_dir / "e6_quantile_p50.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e6_quantile_p50.md")


if __name__ == "__main__":
    print(run_e6_quantile_p50())
