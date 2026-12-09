from __future__ import annotations

import pandas as pd
import pytest

from freight_rate.cleaning import Cleaner
from freight_rate.features import FeatureBuilder
from freight_rate.io import load_train


def test_smoke_pipeline_subset():
    try:
        train = load_train()
    except FileNotFoundError:
        pytest.skip("train not found")
    df = train.head(2000).copy()
    cleaner = Cleaner().fit(df)
    dfc = cleaner.transform(df)
    fb = FeatureBuilder().fit(dfc)
    X = fb.transform(dfc)
    assert len(X) == len(dfc)
    assert not X.isna().any().any()
