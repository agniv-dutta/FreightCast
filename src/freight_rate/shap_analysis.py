from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_train


def run_shap(n: int = 300) -> str:
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    if not artifacts_path.exists():
        return "No artifacts."
    try:
        import shap
    except Exception as e:
        out = config.PATHS.reports_dir / "shap_summary.md"
        out.write_text(f"# SHAP\n\nSHAP not available or failed to import: {e}\n", encoding="utf-8")
        return str(out)

    artifacts = joblib.load(artifacts_path)
    cleaner = artifacts["cleaner"]
    fb = artifacts["feature_builder"]
    feat_cols = artifacts.get("feat_cols", [])

    # try ensemble first, else single model
    model = None
    ens = artifacts.get("model_hgb_ensemble", [])
    if ens:
        model = ens[0].model
    elif "model" in artifacts and getattr(artifacts["model"], "model", None) is not None:
        model = artifacts["model"].model

    if model is None:
        out = config.PATHS.reports_dir / "shap_summary.md"
        out.write_text("# SHAP\n\nNo usable model found in artifacts.\n", encoding="utf-8")
        return str(out)

    train = load_train().sample(n=min(n, len(load_train())), random_state=42)
    trc = cleaner.transform(train)
    X = fb.transform(trc)
    for c in feat_cols:
        if c not in X.columns:
            X[c] = 0.0
    X2 = X[feat_cols].fillna(0.0)

    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X2)
        mean_abs = np.mean(np.abs(sv), axis=0)
        order = np.argsort(-mean_abs)[:15]
        lines = ["# SHAP Summary (proxy model)", "", "| feature | mean|SHAP| |", "|---|---|"]
        for i in order:
            lines.append(f"| {feat_cols[i]} | {float(mean_abs[i]):.4f} |")
        out = config.PATHS.reports_dir / "shap_summary.md"
        out.write_text("\n".join(lines), encoding="utf-8")
        return str(out)
    except Exception as e:
        out = config.PATHS.reports_dir / "shap_summary.md"
        out.write_text(f"# SHAP\n\nFailed: {e}\n", encoding="utf-8")
        return str(out)


if __name__ == "__main__":
    print(run_shap())
