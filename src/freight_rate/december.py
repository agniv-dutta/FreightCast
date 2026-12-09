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
        if "model" in artifacts and "cleaner" in artifacts and "feature_builder" in artifacts:
            cleaner = artifacts["cleaner"]
            fb = artifacts["feature_builder"]
            model = artifacts["model"]
            feat_cols = artifacts.get("feat_cols", None)
            # build a df-like structure: december has no lat/lon in file; try to map from train cities
            from .io import load_train

            tr = load_train()
            # lookup coords
            coord_map = {}
            for _, r in tr[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates("pickup").iterrows():
                coord_map[r["pickup"]] = (float(r["pickup_lat"]), float(r["pickup_lon"]))
            for _, r in tr[["delivery", "delivery_lat", "delivery_lon"]].drop_duplicates("delivery").iterrows():
                coord_map.setdefault(r["delivery"], (float(r["delivery_lat"]), float(r["delivery_lon"])))
            dec2 = dec.copy()
            dec2["pickup_lat"] = dec2["pickup"].map(lambda x: coord_map.get(x, (0.0, 0.0))[0])
            dec2["pickup_lon"] = dec2["pickup"].map(lambda x: coord_map.get(x, (0.0, 0.0))[1])
            dec2["delivery_lat"] = dec2["delivery"].map(lambda x: coord_map.get(x, (0.0, 0.0))[0])
            dec2["delivery_lon"] = dec2["delivery"].map(lambda x: coord_map.get(x, (0.0, 0.0))[1])
            # minimal required cols
            dec2["market_index"] = 1.0
            dec2["quote_signal"] = 1.0
            dec2[config.DATE_COL] = pd.to_datetime(dec2[config.DATE_COL])
            dec2 = cleaner.transform(dec2)
            Xd = fb.transform(dec2)
            if feat_cols is not None:
                for c in feat_cols:
                    if c not in Xd.columns:
                        Xd[c] = 0.0
                Xd = Xd[feat_cols]
            Xd = Xd.fillna(0.0).values
            preds = model.predict(Xd)
            out = dec.copy()
            out["predicted_rate"] = np.round(np.clip(preds, 0.01, None), 2)
        else:
            median_rate = float(artifacts.get("median_rate", 2000.0))
            out = dec.copy()
            out["predicted_rate"] = round(median_rate, 2)
    else:
        out = dec.copy()
        out["predicted_rate"] = 2000.0

    out_dir = config.PATHS.outputs_dir
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "december_chart_inputs_completed.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
