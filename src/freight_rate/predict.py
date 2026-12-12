from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config, tracking
from .io import load_validation, load_template


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation")
    parser.add_argument("--no-stack", action="store_true", help="Do not use exported stack; use model_artifacts blend path.")
    args = parser.parse_args()

    if args.split != "validation":
        raise ValueError("Only split=validation is implemented in this scaffold.")

    mlflow = tracking.configure_tracking()
    model_uri = f"models:/{tracking.MODEL_NAME}@{tracking.MODEL_ALIAS}"
    model = mlflow.pyfunc.load_model(model_uri)
    val = load_validation()
    preds = np.asarray(model.predict(val), dtype=float)

    sub = pd.DataFrame({"load_id": val["load_id"].astype(str), "predicted_rate": preds})
    try:
        tmpl = load_template()
        tmpl_ids = list(tmpl["load_id"].astype(str))
        sub = sub.set_index("load_id").loc[tmpl_ids].reset_index()
    except Exception:
        pass
    assert len(sub) == 12000
    assert sub["load_id"].is_unique
    assert (sub["predicted_rate"] > 0).all()
    sub["predicted_rate"] = sub["predicted_rate"].round(2)
    out_dir = config.PATHS.outputs_dir
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "validation_predictions.csv"
    sub.to_csv(out_path, index=False)
    print(f"Wrote {out_path} rows={len(sub)} min={sub['predicted_rate'].min():.2f} median={sub['predicted_rate'].median():.2f} max={sub['predicted_rate'].max():.2f} model={model_uri}")


if __name__ == "__main__":
    main()
