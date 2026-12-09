from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_train, load_validation


def run_error_analysis() -> str:
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"

    lines = ["# Error Analysis", ""]

    if oof_path.exists():
        oof = pd.read_csv(oof_path)
        oof["abs_err"] = (oof["y_true"] - oof["pred_loghgb"]).abs()
        lines.append("## OOF (LogHGB) summary (from temporal CV)")
        lines.append(f"- rows: {len(oof)}")
        lines.append(f"- MAE: {oof['abs_err'].mean():.2f}")
        lines.append(f"- RMSE: {np.sqrt(((oof['y_true'] - oof['pred_loghgb']) ** 2).mean()):.2f}")
        # by fold
        g = oof.groupby("fold").apply(lambda x: pd.Series({
            "mae": (x["y_true"] - x["pred_loghgb"]).abs().mean(),
            "rmse": np.sqrt(((x["y_true"] - x["pred_loghgb"]) ** 2).mean()),
        })).reset_index()
        lines.append("\n### By fold")
        lines.append("| " + " | ".join(g.columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(g.columns)) + " |")
        for _, r in g.iterrows():
            lines.append("| " + " | ".join([str(v) for v in r.values]) + " |")
        lines.append("\n### By equipment (OOF)")
        g2 = oof.groupby("equipment").apply(lambda x: pd.Series({
            "mae": (x["y_true"] - x["pred_loghgb"]).abs().mean(),
            "count": len(x),
        })).reset_index()
        lines.append("| " + " | ".join(g2.columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(g2.columns)) + " |")
        for _, r in g2.iterrows():
            lines.append("| " + " | ".join([str(v) for v in r.values]) + " |")
    else:
        lines.append("No OOF file found at `outputs/oof_predictions.csv`. Run `python -m freight_rate.cv_train` first.")

    # validation sanity
    if artifacts_path.exists():
        artifacts = joblib.load(artifacts_path)
        val = load_validation()
        cleaner = artifacts["cleaner"]
        fb = artifacts["feature_builder"]
        model = artifacts["model"]
        feat_cols = artifacts.get("feat_cols", [])
        vac = cleaner.transform(val)
        Xv = fb.transform(vac)
        for c in feat_cols:
            if c not in Xv.columns:
                Xv[c] = 0.0
        Xv2 = Xv[feat_cols].fillna(0.0).values
        preds = np.clip(np.asarray(model.predict(Xv2), dtype=float), 0.01, None)
        lines.append("\n## Validation prediction sanity")
        lines.append(f"- rows: {len(preds)}")
        lines.append(f"- min/median/max: {preds.min():.2f} / {np.median(preds):.2f} / {preds.max():.2f}")
        train = load_train()
        if config.TARGET_COL in train.columns:
            tr_rates = train[config.TARGET_COL].astype(float).values
            lines.append(f"- train rate min/median/max: {tr_rates.min():.2f} / {np.median(tr_rates):.2f} / {tr_rates.max():.2f}")

    out = config.PATHS.reports_dir / "error_analysis.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    print(run_error_analysis())
