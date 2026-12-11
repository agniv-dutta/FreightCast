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


def run_weighted_cv_integration(half_life_days: int = 60) -> str:
    df = load_train().copy()
    df["date"] = pd.to_datetime(df["date"])
    maxd = df["date"].max()
    df["days_old"] = (maxd - df["date"]).dt.days
    df["w_decay"] = (0.5 ** (df["days_old"] / float(half_life_days))).clip(lower=0.01)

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
        wtr = tr.loc[trc.index, "w_decay"].values

        ytr_log = np.log1p(np.clip(ytr, 0, None))
        # weighted
        m = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=200, random_state=42)
        try:
            m.fit(Xtr2, ytr_log, sample_weight=wtr)
        except TypeError:
            m.fit(Xtr2, ytr_log)
        p = np.clip(np.expm1(m.predict(Xva2)), 0.01, None)
        e = evaluate(yva, p)
        rows.append({"fold": fold.name, "model": f"HGB_weighted_hl{half_life_days}", **e})

    out = pd.DataFrame(rows)
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "e4_weighted_integration_cv.csv", index=False)
    summary = {"half_life_days": half_life_days, "rows": len(rows), "mean_mae": float(out["mae"].mean()) if len(out) else None}
    (out_dir / "e4_weighted_integration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "e4_weighted_integration.md").write_text(
        f"# E4 weighted integration CV\n\nHalf-life {half_life_days} days. Mean MAE: {summary['mean_mae']}\n\nArtifacts: `reports/e4_weighted_integration_cv.csv`, `reports/e4_weighted_integration_summary.json`.\n",
        encoding="utf-8",
    )
    return str(out_dir / "e4_weighted_integration.md")


if __name__ == "__main__":
    print(run_weighted_cv_integration())