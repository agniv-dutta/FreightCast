from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_train, load_validation


def run_error_analysis() -> str:
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    if not artifacts_path.exists():
        return "No artifacts found; run training first."

    artifacts = joblib.load(artifacts_path)
    cleaner = artifacts["cleaner"]
    fb = artifacts["feature_builder"]
    model = artifacts["model"]
    feat_cols = artifacts.get("feat_cols", [])

    train = load_train()
    val = load_validation()
    trc = cleaner.transform(train)
    vac = cleaner.transform(val)

    Xv = fb.transform(vac)
    for c in feat_cols:
        if c not in Xv.columns:
            Xv[c] = 0.0
    Xv2 = Xv[feat_cols].fillna(0.0).values
    preds = np.asarray(model.predict(Xv2), dtype=float)
    preds = np.clip(preds, 0.01, None)

    # We don't have labels for validation; do a quick sanity summary on predictions vs train distribution
    lines = ["# Error Analysis (scaffold)", ""]
    lines.append("## Validation prediction sanity")
    lines.append(f"- rows: {len(preds)}")
    lines.append(f"- min/median/max: {preds.min():.2f} / {np.median(preds):.2f} / {preds.max():.2f}")
    if config.TARGET_COL in train.columns:
        tr_rates = train[config.TARGET_COL].astype(float).values
        lines.append(f"- train rate min/median/max: {tr_rates.min():.2f} / {np.median(tr_rates):.2f} / {tr_rates.max():.2f}")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Validation labels are not available in this dataset; OOF-based residual/error plots require CV predictions saved during training.")
    lines.append("- Next: save OOF preds per fold in `cv_train.py`, then compute residuals, segments, SHAP (if time), and perturbation checks.")

    out = config.PATHS.reports_dir / "error_analysis.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    print(run_error_analysis())
