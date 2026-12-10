from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .io import load_train


def run_e3() -> str:
    tr = load_train().copy()
    tr["date"] = pd.to_datetime(tr["date"])
    tr["month"] = tr["date"].dt.to_period("M").astype(str)
    monthly = tr.groupby("month")["market_index"].agg(["mean", "median", "std"]).reset_index()
    out_dir = config.PATHS.reports_dir
    monthly.to_csv(out_dir / "e3_monthly_market_index_stats.csv", index=False)
    summary = {
        "note": "Simple monthly market_index stats (no Kalman); placeholder for regime experiments.",
        "n_months": int(len(monthly)),
    }
    (out_dir / "e3_market_regime_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E3: Market regime / nowcasting (scaffold)",
        "",
        "Computed monthly stats of `market_index` (train). Full Kalman/nowcast not implemented here.",
        "",
        "Artifacts: `reports/e3_monthly_market_index_stats.csv`, `reports/e3_market_regime_summary.json`.",
    ]
    (out_dir / "e3_market_regime.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e3_market_regime.md")


if __name__ == "__main__":
    print(run_e3())
