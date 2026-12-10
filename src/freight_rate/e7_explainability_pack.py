from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_train


def run_e7(n: int = 300) -> str:
    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not artifacts_path.exists():
        (out_dir / "explainability.md").write_text("# Explainability\n\nNo artifacts.\n", encoding="utf-8")
        return str(out_dir / "explainability.md")

    try:
        import shap
    except Exception as e:
        (out_dir / "explainability.md").write_text(f"# Explainability (E7)\n\nSHAP unavailable: {e}\n", encoding="utf-8")
        return str(out_dir / "explainability.md")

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
        (out_dir / "explainability.md").write_text("# Explainability (E7)\n\nNo model.\n", encoding="utf-8")
        return str(out_dir / "explainability.md")

    tr = load_train().sample(n=min(n, len(load_train())), random_state=42)
    trc = cleaner.transform(tr)
    X = fb.transform(trc)
    for c in feat_cols:
        if c not in X.columns:
            X[c] = 0.0
    X2 = X[feat_cols].fillna(0.0).copy()
    if "equipment" in trc.columns:
        X2["_equipment"] = trc["equipment"].values

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X2[feat_cols])
    mean_abs = np.mean(np.abs(sv), axis=0)
    order = np.argsort(-mean_abs)[:25]

    lines = [
        "# Explainability (E7)",
        "",
        "Proxy model: first HGB estimator from saved ensemble (when available).",
        "",
        "## Global top features (mean |SHAP|)",
        "",
        "| rank | feature | mean|SHAP| |",
        "|---:|---|---:|",
    ]
    for rank, i in enumerate(order, 1):
        lines.append(f"| {rank} | {feat_cols[i]} | {float(mean_abs[i]):.4f} |")

    # per-equipment top-5 (if equipment column present)
    if "_equipment" in X2.columns:
        lines += ["", "## Top features by equipment (mean |SHAP|, top 5 each)", ""]
        for eq in sorted(X2["_equipment"].dropna().unique()):
            mask = X2["_equipment"] == eq
            if mask.sum() < 10:
                continue
            sv_eq = sv[mask.values]
            ma_eq = np.mean(np.abs(sv_eq), axis=0)
            oeq = np.argsort(-ma_eq)[:5]
            lines.append(f"### {eq} (n={int(mask.sum())})")
            for j in oeq:
                lines.append(f"- {feat_cols[j]}: {float(ma_eq[j]):.4f}")
            lines.append("")

    pos = list(range(min(8, len(X2))))
    lines += ["", "## Worked examples (up to 8 rows)", ""]
    for j, p in enumerate(pos):
        row = X2[feat_cols].iloc[p : p + 1]
        sv_row = explainer.shap_values(row)[0]
        top = np.argsort(-np.abs(sv_row))[:5]
        eqv = X2["_equipment"].iloc[p] if "_equipment" in X2.columns else "n/a"
        lines.append(f"### Example {j+1} (equipment={eqv})")
        for t in top:
            lines.append(f"- {feat_cols[t]}: shap={float(sv_row[t]):.4f}, value={float(row.iloc[0][feat_cols[t]]):.4f}")
        lines.append("")

    (out_dir / "explainability.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "explainability.md")


if __name__ == "__main__":
    print(run_e7())