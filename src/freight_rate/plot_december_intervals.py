from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train


def main():
    dec_path = config.PATHS.raw_dir / "december_chart_inputs.csv"
    if not dec_path.exists():
        print("missing december_chart_inputs.csv")
        return
    dec = pd.read_csv(dec_path)
    qpath = config.PATHS.root / "artifacts" / "quantile_models.joblib"
    if not qpath.exists():
        print("missing quantile_models.joblib")
        return
    art = joblib.load(qpath)
    cleaner = art["cleaner"]
    fb = art["fb"]
    models = art["models"]
    # build features
    tr = load_train()
    # refit cleaner/fb on full train context used
    dec["date"] = pd.to_datetime(dec["date"])
    dec_c = cleaner.transform(dec.rename(columns={"predicted_rate": "posted_rate"}) if "predicted_rate" in dec.columns else dec)
    # ensure columns align
    X = fb.transform(dec_c)
    # numeric
    cols = [c for c in X.columns if np.issubdtype(X[c].dtype, np.number)]
    X2 = X[cols].fillna(0.0).values
    p10 = np.clip(models["q10"].predict(X2), 0.01, None)
    p50 = np.clip(models["q50"].predict(X2), 0.01, None)
    p90 = np.clip(models["q90"].predict(X2), 0.01, None)
    # monotone
    stacked = np.vstack([p10, p50, p90]).T
    stacked.sort(axis=1)
    p10, p50, p90 = stacked[:, 0], stacked[:, 1], stacked[:, 2]
    dec_out = dec.copy()
    dec_out["p10"] = p10
    dec_out["p50"] = p50
    dec_out["p90"] = p90
    out_dir = config.PATHS.reports_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    ax.plot(dec_out["date"], dec_out["p50"], label="p50", color="black")
    ax.fill_between(dec_out["date"], dec_out["p10"], dec_out["p90"], color="blue", alpha=0.2, label="p10-p90")
    ax.set_title("December predicted intervals (quantile LGB)")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "december_intervals.png"
    fig.savefig(p)
    plt.close(fig)
    print(p)


if __name__ == "__main__":
    main()
