from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .io import load_train


def run_e7_pdp_ice(n: int = 400) -> list[str]:
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    figs_dir = config.PATHS.reports_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    if not artifacts_path.exists():
        return saved
    artifacts = joblib.load(artifacts_path)
    cleaner = artifacts["cleaner"]
    fb = artifacts["feature_builder"]
    feat_cols = artifacts.get("feat_cols", [])
    model = None
    ens = artifacts.get("model_hgb_ensemble", [])
    if ens:
        model = ens[0].model
    elif "model" in artifacts and getattr(artifacts["model"], "model", None) is not None:
        model = artifacts["model"].model
    if model is None:
        return saved

    tr = load_train().sample(n=min(n, len(load_train())), random_state=42)
    trc = cleaner.transform(tr)
    X = fb.transform(trc)
    for c in feat_cols:
        if c not in X.columns:
            X[c] = 0.0
    X2 = X[feat_cols].fillna(0.0).copy()

    # PDP-like for log_distance if present
    if "log_distance" in X2.columns:
        xs = np.linspace(X2["log_distance"].quantile(0.05), X2["log_distance"].quantile(0.95), 20)
        means = []
        for xv in xs:
            Xtmp = X2.copy()
            Xtmp["log_distance"] = xv
            pred_log = model.predict(Xtmp.values)
            means.append(float(np.mean(np.expm1(pred_log))))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xs, means, marker="o")
        ax.set_title("PDP proxy: log_distance vs mean predicted rate")
        ax.set_xlabel("log_distance")
        ax.set_ylabel("mean predicted rate (approx)")
        p = figs_dir / "e7_pdp_log_distance.png"
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # ICE-like for a few samples on log_distance
    if "log_distance" in X2.columns:
        xs = np.linspace(X2["log_distance"].quantile(0.05), X2["log_distance"].quantile(0.95), 15)
        sample = X2.sample(n=min(10, len(X2)), random_state=42)
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, (_, row) in enumerate(sample.iterrows()):
            curves = []
            for xv in xs:
                Xtmp = row.copy()
                Xtmp["log_distance"] = xv
                pred_log = model.predict(Xtmp.values.reshape(1, -1))
                curves.append(float(np.expm1(pred_log)[0]))
            ax.plot(xs, curves, alpha=0.5)
        ax.set_title("ICE proxy (10 samples): log_distance")
        ax.set_xlabel("log_distance")
        ax.set_ylabel("predicted rate (approx)")
        p = figs_dir / "e7_ice_log_distance.png"
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    return saved


if __name__ == "__main__":
    print(run_e7_pdp_ice())