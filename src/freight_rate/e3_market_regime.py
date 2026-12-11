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
    monthly = tr.groupby("month")["market_index"].agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
    monthly["mean_roll3"] = monthly["mean"].rolling(3, min_periods=1).mean()
    monthly["delta_mean_vs_prev"] = monthly["mean"].diff()

    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out_dir / "e3_monthly_market_index_stats.csv", index=False)

    summary = {
        "n_months": int(len(monthly)),
        "overall_mean_market_index": float(tr["market_index"].mean(skipna=True)),
        "overall_std_market_index": float(tr["market_index"].std(skipna=True)),
        "largest_monthly_mean_jump": float(monthly["delta_mean_vs_prev"].max(skipna=True)) if len(monthly) else None,
        "largest_monthly_mean_drop": float(monthly["delta_mean_vs_prev"].min(skipna=True)) if len(monthly) else None,
        "note": "Extended monthly stats + rolling mean + deltas (still no Kalman; scaffold+).",
    }
    (out_dir / "e3_market_regime_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E3: Market regime / nowcasting (extended scaffold)",
        "",
        "Monthly `market_index` stats with rolling mean and month-to-month deltas from train.",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "Artifacts: `reports/e3_monthly_market_index_stats.csv`, `reports/e3_market_regime_summary.json`.",
    ]
    (out_dir / "e3_market_regime.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e3_market_regime.md")


if __name__ == "__main__":
    print(run_e3())
