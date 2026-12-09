from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_december_inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    dec_path = config.DECEMBER_PATH
    dec = load_december_inputs(dec_path)

    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    if artifacts_path.exists():
        artifacts = joblib.load(artifacts_path)
        median_rate = float(artifacts["median_rate"])
    else:
        median_rate = 2000.0

    # naive: use median_rate for all days (placeholder)
    out = dec.copy()
    out["predicted_rate"] = median_rate
    out["predicted_rate"] = out["predicted_rate"].round(2)

    out_dir = config.PATHS.outputs_dir
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "december_chart_inputs_completed.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
