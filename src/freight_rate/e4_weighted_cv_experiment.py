from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train
from .validation import evaluate, temporal_folds


def run_e4_weighted_cv(half_life_days: int = 60) -> str:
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
        wtr = tr.loc[trc.index, "w_decay"].values if "w_decay" in tr.columns else np.ones(len(trc))

        # unweighted
        ytr_log = np.log1p(np.clip(ytr, 0, None))
        m0 = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=200, random_state=42)
        m0.fit(Xtr2, ytr_log)
        p0 = np.clip(np.expm1(m0.predict(Xva2)), 0.01, None)
        e0 = evaluate(yva, p0)
        rows.append({"fold": fold.name, "weighted": False, **e0})

        # weighted
        m1 = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.08, max_iter=200, random_state=42)
        m1.fit(Xtr2, ytr_log, sample_weight=wtr)
        p1 = np.clip(np.expm1(m1.predict(Xva2)), 0.01, None)
        e1 = evaluate(yva, p1)
        rows.append({"fold": fold.name, "weighted": True, **e1})

    out_df = pd.DataFrame(rows)
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "e4_weighted_cv_results.csv", index=False)

    # summary
    g = out_df.groupby("weighted")[["mae", "rmse", "mape", "r2"]].mean().reset_index()
    summary = {
        "half_life_days": half_life_days,
        "note": "Quick HGB (log-target) CV with/without sample_weight=w_decay; not the full production ensemble.",
        "mean_metrics": g.to_dict(orient="records"),
    }
    (out_dir / "e4_weighted_cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E4: Weighted CV experiment (decay sample weights)",
        "",
        f"Half-life: {half_life_days} days, weights `w = 0.5^(days_old/half_life)` clipped to >=0.01.",
        "",
        "## Mean metrics by weighted flag",
        "",
        g.to_string(index=False),
        "",
        "Artifacts: `reports/e4_weighted_cv_results.csv`, `reports/e4_weighted_cv_summary.json`.",
    ]
    (out_dir / "e4_weighted_cv.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e4_weighted_cv.md")


if __name__ == "__main__":
    print(run_e4_weighted_cv())
