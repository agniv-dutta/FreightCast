from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .io import load_train


def run_e3_kalman() -> str:
    tr = load_train().copy()
    tr["date"] = pd.to_datetime(tr["date"])
    tr["month"] = tr["date"].dt.to_period("M").astype(str)
    monthly = tr.groupby("month")["market_index"].mean().reset_index().sort_values("month")
    y = monthly["market_index"].values.astype(float)

    # very simple 1D "Kalman-like" smoothing: exponential moving average as proxy (documented)
    alpha = 0.4
    sm = np.zeros_like(y)
    sm[0] = y[0]
    for i in range(1, len(y)):
        sm[i] = alpha * y[i] + (1 - alpha) * sm[i - 1]

    monthly["smoothed_ema_alpha04"] = sm
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out_dir / "e3_market_index_smoothed.csv", index=False)

    summary = {
        "method": "EMA proxy for Kalman-like smoothing (alpha=0.4), documented as scaffold+ experiment",
        "n_months": int(len(monthly)),
        "first": float(y[0]) if len(y) else None,
        "last_raw": float(y[-1]) if len(y) else None,
        "last_smoothed": float(sm[-1]) if len(sm) else None,
    }
    (out_dir / "e3_kalman_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# E3: Kalman-like smoothing (EMA proxy)",
        "",
        "Applied EMA smoothing (alpha=0.4) to monthly mean market_index as a lightweight proxy experiment.",
        "",
        "Artifacts: `reports/e3_market_index_smoothed.csv`, `reports/e3_kalman_summary.json`.",
    ]
    (out_dir / "e3_kalman.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e3_kalman.md")


if __name__ == "__main__":
    print(run_e3_kalman())
