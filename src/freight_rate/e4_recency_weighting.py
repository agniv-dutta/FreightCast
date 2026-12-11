from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .io import load_train


def run_e4() -> str:
    tr = load_train().copy()
    tr["date"] = pd.to_datetime(tr["date"])
    maxd = tr["date"].max()
    tr["days_old"] = (maxd - tr["date"]).dt.days
    tr["w_decay_30"] = (0.5 ** (tr["days_old"] / 30.0)).clip(lower=0.01)
    tr["w_decay_60"] = (0.5 ** (tr["days_old"] / 60.0)).clip(lower=0.01)
    tr["w_decay_90"] = (0.5 ** (tr["days_old"] / 90.0)).clip(lower=0.01)

    summary = {
        "max_date": str(maxd.date()),
        "mean_w_decay_30": float(tr["w_decay_30"].mean()),
        "mean_w_decay_60": float(tr["w_decay_60"].mean()),
        "mean_w_decay_90": float(tr["w_decay_90"].mean()),
        "median_days_old": float(tr["days_old"].median()),
        "note": "Multiple half-life decay weights computed (demo); not wired into training in this scaffold.",
    }
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e4_recency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # small sample table
    sample = tr[["load_id", "date", "days_old", "w_decay_30", "w_decay_60", "w_decay_90"]].head(200)
    sample.to_csv(out_dir / "e4_recency_sample_weights.csv", index=False)

    lines = [
        "# E4: Recency weighting (extended scaffold)",
        "",
        "Computed half-life 30/60/90 decay weights (demo). Not integrated into CV/training yet.",
        "",
        "Artifacts: `reports/e4_recency_summary.json`, `reports/e4_recency_sample_weights.csv`.",
    ]
    (out_dir / "e4_recency.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e4_recency.md")


if __name__ == "__main__":
    print(run_e4())
