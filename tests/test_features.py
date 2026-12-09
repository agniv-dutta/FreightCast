from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate.cleaning import Cleaner
from freight_rate.features import FeatureBuilder
from freight_rate.io import load_train, load_validation, load_december_inputs


def test_features_basic_contract():
    try:
        train = load_train()
        val = load_validation()
        dec = load_december_inputs()
    except FileNotFoundError:
        pytest.skip("data files not found")

    cleaner = Cleaner().fit(train)
    trc = cleaner.transform(train)
    vac = cleaner.transform(val)
    # dec needs lat/lon from lookup in full pipeline; for now just check builder runs on aligned cols if present
    fb = FeatureBuilder().fit(trc)
    Xtr = fb.transform(trc)
    Xva = fb.transform(vac)
    assert list(Xtr.columns) == list(Xva.columns)
    assert not Xtr.isna().any().any()
    assert not np.isinf(Xtr.to_numpy(dtype=float)).any()
