from __future__ import annotations

import json
from pathlib import Path

from . import config


def run_mlflow_note() -> str:
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    note = {
        "mlflow": "optional",
        "status": "scaffold",
        "instructions": "Install mlflow and call mlflow.start_run() around cv_train to log params/metrics/artifacts. This file is a placeholder note.",
    }
    p = out_dir / "mlflow_note.json"
    p.write_text(json.dumps(note, indent=2), encoding="utf-8")
    return str(p)


if __name__ == "__main__":
    print(run_mlflow_note())
