from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from freight_rate import config
from freight_rate.io import load_template


def test_validation_predictions_format():
    p = config.PATHS.outputs_dir / "validation_predictions.csv"
    if not p.exists():
        pytest.skip("validation_predictions.csv not found")
    df = pd.read_csv(p)
    assert list(df.columns) == ["load_id", "predicted_rate"]
    assert len(df) == 12000
    assert df["load_id"].is_unique
    assert (df["predicted_rate"] > 0).all()
    tmpl = load_template()
    assert list(df["load_id"].astype(str)) == list(tmpl["load_id"].astype(str))
