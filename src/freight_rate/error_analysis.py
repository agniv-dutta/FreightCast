from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_train, load_validation
from .plot_error_analysis import plot_error_analysis


def run_error_analysis() -> str:
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"

    lines = ["# Error Analysis", ""]

    # generate plots
    try:
        figs = plot_error_analysis()
        if figs:
            lines.append("## Plots (saved)")
            for f in figs:
                rel = Path(f).name
                lines.append(f"- `reports/figures/{rel}`")
            lines.append("")
    except Exception as e:
        lines.append(f"Plot generation failed: {e}\n")

    if oof_path.exists():
        oof = pd.read_csv(oof_path)
        pred_col = "pred_blend" if "pred_blend" in oof.columns else ("pred_loghgb" if "pred_loghgb" in oof.columns else None)
        if pred_col:
            oof["abs_err"] = (oof["y_true"] - oof[pred_col]).abs()
            lines.append(f"## OOF summary ({pred_col}) from temporal CV")
            lines.append(f"- rows: {len(oof)}")
            lines.append(f"- MAE: {oof['abs_err'].mean():.2f}")
            lines.append(f"- RMSE: {np.sqrt(((oof['y_true'] - oof[pred_col]) ** 2).mean()):.2f}")
            g = oof.groupby("fold", as_index=False).apply(
                lambda x: pd.Series({"mae": (x["y_true"] - x[pred_col]).abs().mean(), "rmse": np.sqrt(((x["y_true"] - x[pred_col]) ** 2).mean())})
            )
            lines.append("\n### By fold")
            lines.append("| " + " | ".join(g.columns) + " |")
            lines.append("| " + " | ".join(["---"] * len(g.columns)) + " |")
            for _, r in g.iterrows():
                lines.append("| " + " | ".join([str(v) for v in r.values]) + " |")
            g2 = oof.groupby("equipment", as_index=False).apply(
                lambda x: pd.Series({"mae": (x["y_true"] - x[pred_col]).abs().mean(), "count": len(x)})
            )
            lines.append("\n### By equipment")
            lines.append("| " + " | ".join(g2.columns) + " |")
            lines.append("| " + " | ".join(["---"] * len(g2.columns)) + " |")
            for _, r in g2.iterrows():
                lines.append("| " + " | ".join([str(v) for v in r.values]) + " |")
        else:
            lines.append("OOF file has no recognized prediction columns.")
    else:
        lines.append("No OOF file found at `outputs/oof_predictions.csv`. Run `python -m freight_rate.cv_train` first.")

    if artifacts_path.exists():
        artifacts = joblib.load(artifacts_path)
        val = load_validation()
        cleaner = artifacts["cleaner"]
        fb = artifacts["feature_builder"]
        # predict with available models
        vac = cleaner.transform(val)
        Xv = fb.transform(vac)
        feat_cols = artifacts.get("feat_cols", [])
        for c in feat_cols:
            if c not in Xv.columns:
                Xv[c] = 0.0
        Xv2 = Xv[feat_cols].fillna(0.0).values
        if "model_ridge" in artifacts and "model_hgb" in artifacts:
            preds = 0.5 * np.asarray(artifacts["model_ridge"].predict(Xv2)) + 0.5 * np.asarray(artifacts["model_hgb"].predict(Xv2))
        else:
            preds = np.asarray(artifacts.get("model", artifacts.get("model_hgb")).predict(Xv2))
        preds = np.clip(preds, 0.01, None)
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
