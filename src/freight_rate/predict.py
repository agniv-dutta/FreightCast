from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .io import load_validation, load_template


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()

    artifacts_path = config.PATHS.root / "artifacts" / "model_artifacts.joblib"
    if not artifacts_path.exists():
        raise FileNotFoundError(f"Artifacts not found: {artifacts_path}. Run train first.")

    artifacts = joblib.load(artifacts_path)
    cleaner = artifacts["cleaner"]
    fb = artifacts["feature_builder"]
    median_rate = float(artifacts["median_rate"])

    if args.split != "validation":
        raise ValueError("Only split=validation is implemented in this scaffold.")

    val = load_validation()
    vac = cleaner.transform(val)
    _ = fb.transform(vac)  # features not used by naive baseline but pipeline exercised
    preds = np.full(len(val), median_rate, dtype=float)

    # build submission
    sub = pd.DataFrame({"load_id": val["load_id"].astype(str), "predicted_rate": preds})
    # enforce template order
    try:
        tmpl = load_template()
        tmpl_ids = list(tmpl["load_id"].astype(str))
        sub = sub.set_index("load_id").loc[tmpl_ids].reset_index()
    except Exception:
        pass

    # assertions
    assert len(sub) == 12000
    assert sub["load_id"].is_unique
    assert (sub["predicted_rate"] > 0).all()
    sub["predicted_rate"] = sub["predicted_rate"].round(2)

    out_dir = config.PATHS.outputs_dir
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "validation_predictions.csv"
    sub.to_csv(out_path, index=False)
    print(f"Wrote {out_path} rows={len(sub)} min={sub['predicted_rate'].min():.2f} median={sub['predicted_rate'].median():.2f} max={sub['predicted_rate'].max():.2f}")


if __name__ == "__main__":
    main()
