from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_train


def run_e7(n: int = 200) -> str:
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not artifacts_path.exists():
        (out_dir / "explainability.md").write_text("# Explainability\n\nNo artifacts.\n", encoding="utf-8")
        return str(out_dir / "explainability.md")

    artifacts = joblib.load(artifacts_path)
    cleaner = artifacts["cleaner"]
    fb = artifacts["feature_builder"]
    feat_cols = artifacts.get("feat_cols", [])

    try:
        import shap
    except Exception as e:
        (out_dir / "explainability.md").write_text(f"# Explainability\n\nSHAP unavailable: {e}\n", encoding="utf-8")
        return str(out_dir / "explainability.md")

    model = None
    ens = artifacts.get("model_hgb_ensemble", [])
    if ens:
        model = ens[0].model
    elif "model" in artifacts and getattr(artifacts["model"], "model", None) is not None:
        model = artifacts["model"].model
    if model is None:
        (out_dir / "explainability.md").write_text("# Explainability\n\nNo model.\n", encoding="utf-8")
        return str(out_dir / "explainability.md")

    tr = load_train().sample(n=min(n, len(load_train())), random_state=42)
    trc = cleaner.transform(tr)
    X = fb.transform(trc)
    for c in feat_cols:
        if c not in X.columns:
            X[c] = 0.0
    X2 = X[feat_cols].fillna(0.0)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X2)
    mean_abs = np.mean(np.abs(sv), axis=0)
    order = np.argsort(-mean_abs)[:20]

    # per-equipment top features (rough): compute on subsets
    lines = ["# Explainability (E7)", "", "## Global top features (mean |SHAP|, proxy model)", "", "| rank | feature | mean|SHAP| |", "|---:|---|---:|"]
    for rank, i in enumerate(order, 1):
        lines.append(f"| {rank} | {feat_cols[i]} | {float(mean_abs[i]):.4f} |")

    # worked examples (5 rows)
    lines += ["", "## Worked examples (5 random train rows, proxy SHAP top contributors)", ""]
    pos = list(range(min(5, len(X2))))
    for j, p in enumerate(pos):
        row = X2.iloc[p : p + 1]
        sv_row = explainer.shap_values(row)[0]
        top = np.argsort(-np.abs(sv_row))[:5]
        lines.append(f"### Example {j+1}")
        for t in top:
            lines.append(f"- {feat_cols[t]}: shap={float(sv_row[t]):.4f}, value={float(row.iloc[0][feat_cols[t]]):.4f}")
        lines.append("")

    (out_dir / "explainability.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "explainability.md")


if __name__ == "__main__":
    print(run_e7())
