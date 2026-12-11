from __future__ import annotations

import json
from pathlib import Path

from . import config


def log_run_note(params: dict, metrics: dict) -> str:
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"params": params, "metrics": metrics, "note": "Local MLflow-like JSON log (no server)."}
    p = out_dir / "mlflow_run_log.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(p)


if __name__ == "__main__":
    print(log_run_note({"model": "example"}, {"mae": 0.0}))
