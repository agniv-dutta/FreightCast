from __future__ import annotations

import json

import pandas as pd

from . import config
from .io import load_train


def run_e4() -> str:
    tr = load_train().copy()
    tr["date"] = pd.to_datetime(tr["date"])
    maxd = tr["date"].max()
    tr["days_old"] = (maxd - tr["date"]).dt.days
    # simple exponential decay weights (demo)
    tr["w_decay_60"] = (0.5 ** (tr["days_old"] / 60.0)).clip(lower=0.01)
    summary = {
        "max_date": str(maxd.date()),
        "mean_w_decay_60": float(tr["w_decay_60"].mean()),
        "note": "Decay weights computed (demo); not wired into training in this scaffold.",
    }
    out_dir = config.PATHS.reports_dir
    (out_dir / "e4_recency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E4: Recency weighting (scaffold)",
        "",
        "Computed half-life 60-day decay weights as a demo; not integrated into CV training yet.",
        "",
        "Artifact: `reports/e4_recency_summary.json`.",
    ]
    (out_dir / "e4_recency.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e4_recency.md")


if __name__ == "__main__":
    print(run_e4())
