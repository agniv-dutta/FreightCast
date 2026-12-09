from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate.cleaning import Cleaner
from freight_rate.io import load_train, load_validation


def test_cleaning_negative_and_impute_and_shape():
    try:
        train = load_train()
        val = load_validation()
    except FileNotFoundError:
        pytest.skip("data files not found")

    cleaner = Cleaner().fit(train)

    # negative becomes positive
    sample = train.copy().head(10)
    sample.loc[sample.index[0], "weight"] = -1234.0
    out = cleaner.transform(sample)
    assert out.loc[sample.index[0], "weight"] == 1234.0

    # NaN weight imputed using train medians (not validation)
    sample2 = train.copy().head(5)
    sample2.loc[sample2.index[0], "weight"] = np.nan
    out2 = cleaner.transform(sample2)
    assert not np.isnan(out2.loc[sample2.index[0], "weight"])

    # transform validation does not change row count or order
    val_out = cleaner.transform(val)
    assert len(val_out) == len(val)
    assert list(val_out["load_id"]) == list(val["load_id"])

    # idempotent-ish on weights sign: running twice keeps same abs behavior
    out_a = cleaner.transform(sample)
    out_b = cleaner.transform(out_a)
    assert np.allclose(out_a["weight"].fillna(-1).values, out_b["weight"].fillna(-1).values)
