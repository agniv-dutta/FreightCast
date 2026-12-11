from __future__ import annotations

import json

import pandas as pd

from . import config


def run_e6() -> str:
    rows = [
        {"target": "log1p(posted_rate)", "loss/model": "L2 (Ridge/HGB/LGB)", "status": "used (current)", "notes": "Main pipeline in cv_train.py"},
        {"target": "posted_rate (raw)", "loss/model": "MAE (example)", "status": "not_run", "notes": "Would need objective change + eval"},
        {"target": "posted_rate (raw)", "loss/model": "Quantile/Pinball (p50)", "status": "not_run", "notes": "Useful for median robustness"},
        {"target": "residual on log space", "loss/model": "L2 residual HGB", "status": "partial", "notes": "Guarded residual stage in cv_train.py (may be off)"},
    ]
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "e6_objectives_grid.csv", index=False)
    summary = {
        "n_rows": len(rows),
        "primary_used": "log1p(posted_rate) + L2 models + OOF blend/bias (+ optional residual)",
    }
    (out_dir / "e6_objectives_grid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E6: Target/loss objective grid (extended scaffold)",
        "",
        "Logged current objective and alternatives (not all run).",
        "",
        "Artifacts: `reports/e6_objectives_grid.csv`, `reports/e6_objectives_grid_summary.json`.",
    ]
    (out_dir / "e6_objectives_grid.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e6_objectives_grid.md")


if __name__ == "__main__":
    print(run_e6())
