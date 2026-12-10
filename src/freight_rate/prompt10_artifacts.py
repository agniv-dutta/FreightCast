from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def run_prompt10() -> list[str]:
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    outs: list[str] = []
    oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"
    if not oof_path.exists():
        return ["missing oof_predictions.csv"]

    oof = pd.read_csv(oof_path)
    pred_col = None
    for c in ["pred_blend_best_biascorr", "pred_blend_best", "pred_hgb_ensem3", "pred_loghgb", "pred_logridge"]:
        if c in oof.columns:
            pred_col = c
            break
    if pred_col is None:
        pred_cols = [c for c in oof.columns if c.startswith("pred_")]
        pred_col = pred_cols[0] if pred_cols else None
    if pred_col is None:
        return ["no pred column"]

    oof = oof.copy()
    oof["abs_err"] = (oof["y_true"] - oof[pred_col]).abs()
    oof["ape"] = oof["abs_err"] / np.clip(oof["y_true"].abs(), 1e-9, None) * 100.0
    oof["residual"] = oof["y_true"] - oof[pred_col]

    # by equipment
    g_eq = (
        oof.groupby("equipment", as_index=False)
        .agg(n=("y_true", "size"), mae=("abs_err", "mean"), mape=("ape", "mean"), rmse=("residual", lambda x: float(np.sqrt(np.mean(np.square(x))))))
        .sort_values("mae", ascending=False)
    )
    p1 = out_dir / "prompt10_oof_by_equipment.csv"
    g_eq.to_csv(p1, index=False)
    outs.append(str(p1))

    # by distance bins
    oof["dist_bin"] = pd.cut(oof["distance"], bins=[0, 250, 500, 1000, 2000, 50000], labels=["<=250", "250-500", "500-1000", "1000-2000", ">2000"])
    g_db = (
        oof.groupby("dist_bin", as_index=False, observed=True)
        .agg(n=("y_true", "size"), mae=("abs_err", "mean"), mape=("ape", "mean"))
        .sort_values("mae", ascending=False)
    )
    p2 = out_dir / "prompt10_oof_by_distance_bin.csv"
    g_db.to_csv(p2, index=False)
    outs.append(str(p2))

    # by fold
    if "fold" in oof.columns:
        g_f = (
            oof.groupby("fold", as_index=False)
            .agg(n=("y_true", "size"), mae=("abs_err", "mean"), mape=("ape", "mean"))
            .sort_values("fold")
        )
        p3 = out_dir / "prompt10_oof_by_fold.csv"
        g_f.to_csv(p3, index=False)
        outs.append(str(p3))

    # worst 50 errors
    worst = oof.sort_values("abs_err", ascending=False).head(50)[["load_id", "date", "equipment", "distance", "y_true", pred_col, "abs_err", "residual", "fold"]]
    p4 = out_dir / "prompt10_worst50_oof_errors.csv"
    worst.to_csv(p4, index=False)
    outs.append(str(p4))

    # markdown summary
    lines = [
        "# Prompt 10 artifacts (saved)",
        "",
        f"- OOF pred column used: `{pred_col}`",
        f"- Rows: {len(oof)}",
        "",
        "## Files",
    ]
    for o in outs:
        lines.append(f"- `{Path(o).name}`")
    lines += [
        "",
        "## Top equipment by MAE (top 10)",
        "",
        g_eq.head(10).to_string(index=False),
        "",
        "## By distance bin",
        "",
        g_db.to_string(index=False),
    ]
    if "fold" in oof.columns:
        lines += ["", "## By fold", "", g_f.to_string(index=False)]
    (out_dir / "prompt10_summary.md").write_text("\n".join(lines), encoding="utf-8")
    outs.append(str(out_dir / "prompt10_summary.md"))
    return outs


if __name__ == "__main__":
    for p in run_prompt10():
        print(p)
