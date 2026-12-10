from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from freight_rate import config
from freight_rate.io import load_train, load_validation


def main() -> None:
    tr = load_train()
    va = load_validation()
    report = {
        "train_rows": int(len(tr)),
        "val_rows": int(len(va)),
        "distance_mean_train": float(tr["distance"].mean()) if "distance" in tr.columns else None,
        "distance_mean_val": float(va["distance"].mean()) if "distance" in va.columns else None,
        "equipment_train_counts": tr["equipment"].value_counts().to_dict() if "equipment" in tr.columns else {},
        "equipment_val_counts": va["equipment"].value_counts().to_dict() if "equipment" in va.columns else {},
        "note": "Simple drift snapshot (means/counts). Extend with PSI/KS as needed.",
    }
    out = config.PATHS.reports_dir / "drift_snapshot.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
