from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="final")
    args = parser.parse_args()

    train = load_train()
    cleaner = Cleaner().fit(train)
    trc = cleaner.transform(train)

    fb = FeatureBuilder().fit(trc)
    X = fb.transform(trc)

    # simple baseline: predict median log-rate then expm1
    if config.TARGET_COL in train.columns:
        y = train[config.TARGET_COL].astype(float).values
        # baseline: median rate
        median_rate = float(np.median(y))
    else:
        median_rate = 2000.0

    artifacts = {
        "cleaner": cleaner,
        "feature_builder": fb,
        "median_rate": median_rate,
        "feature_cols": fb.feature_cols_,
    }
    out_dir = config.PATHS.root / "artifacts"
    out_dir.mkdir(exist_ok=True)
    joblib.dump(artifacts, out_dir / "model_artifacts.joblib")
    print(f"Saved artifacts to {out_dir / 'model_artifacts.joblib'} (median_rate={median_rate:.2f})")


if __name__ == "__main__":
    main()
