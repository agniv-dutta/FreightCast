from __future__ import annotations

import json

from . import config


def run_e6() -> str:
    rows = [
        {"target": "log1p(posted_rate)", "loss": "L2 (HGB/Ridge)", "status": "used"},
        {"target": "posted_rate", "loss": "MAE/L1", "status": "not run (scaffold)"},
        {"target": "rpm-like features", "loss": "various", "status": "not run (scaffold)"},
    ]
    import pandas as pd

    out_dir = config.PATHS.reports_dir
    pd.DataFrame(rows).to_csv(out_dir / "e6_objectives_grid.csv", index=False)
    lines = [
        "# E6: Target/loss objective grid (scaffold)",
        "",
        "Logged current objective and placeholders for alternatives.",
        "",
        "Artifact: `reports/e6_objectives_grid.csv`.",
    ]
    (out_dir / "e6_objectives_grid.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e6_objectives_grid.md")


if __name__ == "__main__":
    print(run_e6())
