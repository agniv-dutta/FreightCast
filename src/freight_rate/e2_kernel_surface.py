from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from . import config
from .io import load_train


def run_e2_kernel(max_train: int = 12000) -> str:
    tr = load_train().copy()
    tr["rpm"] = tr["posted_rate"] / tr["distance"].replace(0, np.nan)
    tr = tr.dropna(subset=["rpm", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"])
    tr["date"] = pd.to_datetime(tr["date"])
    tr = tr.sort_values("date")
    # use tail as holdout, subsample train for speed
    cut = int(len(tr) * 0.9)
    tr_fit = tr.iloc[:cut].copy()
    tr_hold = tr.iloc[cut:].copy()
    if len(tr_fit) > max_train:
        tr_fit = tr_fit.sample(n=max_train, random_state=42)

    feat_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"]
    Xtr = tr_fit[feat_cols].values.astype(float)
    ytr = tr_fit["rpm"].values.astype(float)
    Xho = tr_hold[feat_cols].values.astype(float)
    yho = tr_hold["rpm"].values.astype(float)

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xho_s = scaler.transform(Xho)

    base_pred = np.full(len(tr_hold), float(tr_fit["rpm"].median()))
    base_mae = float(mean_absolute_error(yho, base_pred))

    kr_mae = None
    try:
        kr = KernelRidge(alpha=5.0, kernel="rbf", gamma=0.05)
        kr.fit(Xtr_s, ytr)
        pred = kr.predict(Xho_s)
        kr_mae = float(mean_absolute_error(yho, pred))
    except Exception as e:
        kr_mae = None

    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "holdout_rows": int(len(tr_hold)),
        "train_fit_rows_used": int(len(tr_fit)),
        "baseline_global_median_rpm_mae": base_mae,
        "kernel_ridge_rbf_mae": kr_mae,
        "note": "Fast KernelRidge (subsampled train) on coords+distance predicting RPM, evaluated on train tail holdout.",
    }
    (out_dir / "e2_kernel_surface_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E2: Kernel ridge city/geo surface experiment (fast)",
        "",
        "KernelRidge (RBF) trained on a subsampled train split to predict RPM, evaluated on train tail holdout.",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "Artifacts: `reports/e2_kernel_surface_summary.json`.",
    ]
    (out_dir / "e2_kernel_surface.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e2_kernel_surface.md")


if __name__ == "__main__":
    print(run_e2_kernel())