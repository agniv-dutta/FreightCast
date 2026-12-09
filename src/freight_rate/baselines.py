from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train
from .validation import evaluate, temporal_folds


def run_baselines() -> str:
    df = load_train()
    folds = temporal_folds(df, date_col=config.DATE_COL, gap_days=7)

    rows: List[Dict] = []

    for fold in folds:
        tr = df.iloc[fold.train_idx].copy()
        va = df.iloc[fold.valid_idx].copy()
        if len(va) == 0:
            continue
        cleaner = Cleaner().fit(tr)
        trc = cleaner.transform(tr)
        vac = cleaner.transform(va)

        y_tr = trc[config.TARGET_COL].astype(float).values
        y_va = vac[config.TARGET_COL].astype(float).values

        # B0: global rpm median * distance
        rpm_tr = (trc[config.TARGET_COL].astype(float) / trc["distance"].astype(float).replace(0, np.nan)).median()
        pred_b0 = (rpm_tr * vac["distance"].astype(float).values)
        m0 = evaluate(y_va, pred_b0)
        rows.append({"fold": fold.name, "model": "B0_global_rpm_median", **m0})

        # B1: per-equipment rpm median * distance
        rpm_eq = (
            trc.assign(_rpm=trc[config.TARGET_COL].astype(float) / trc["distance"].astype(float).replace(0, np.nan))
            .groupby("equipment")["_rpm"].median()
            .to_dict()
        )
        pred_b1 = vac.apply(lambda r: rpm_eq.get(r["equipment"], rpm_tr) * float(r["distance"]), axis=1).values
        m1 = evaluate(y_va, pred_b1)
        rows.append({"fold": fold.name, "model": "B1_eq_rpm_median", **m1})

        # B2: Ridge on simple features predicting log(rate)
        fb = FeatureBuilder().fit(trc)
        Xtr = fb.transform(trc)
        Xva = fb.transform(vac)
        feat_cols = [c for c in Xtr.columns if np.issubdtype(Xtr[c].dtype, np.number)]
        Xtr2 = Xtr[feat_cols].fillna(0.0).values
        Xva2 = Xva[feat_cols].fillna(0.0).values
        ytr_log = np.log1p(np.clip(y_tr, 0, None))
        ridge = Ridge(alpha=1.0, random_state=config.SEED)
        ridge.fit(Xtr2, ytr_log)
        pred_b2 = np.expm1(ridge.predict(Xva2))
        pred_b2 = np.clip(pred_b2, 1.0, None)
        m2 = evaluate(y_va, pred_b2)
        rows.append({"fold": fold.name, "model": "B2_ridge_log", **m2})

    out_df = pd.DataFrame(rows)
    rep_path = config.PATHS.reports_dir / "baseline_results.md"
    # simple markdown table without tabulate
    lines = ["# Baseline Results (temporal CV)", ""]
    lines.append("| " + " | ".join(out_df.columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(out_df.columns)) + " |")
    for _, r in out_df.iterrows():
        lines.append("| " + " | ".join([f"{v}" for v in r.values]) + " |")
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    return str(rep_path)


if __name__ == "__main__":
    print(run_baselines())
