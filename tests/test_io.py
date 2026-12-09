from __future__ import annotations

import pandas as pd
import pytest

from freight_rate import config
from freight_rate.io import load_train, load_validation, load_template, load_december_inputs, validate_schema


def test_contract_train_if_present():
    try:
        df = load_train()
    except FileNotFoundError:
        pytest.skip("train file not found")
    validate_schema(df, "train")
    assert len(df) == 48000
    assert df["load_id"].is_unique
    assert df[config.DATE_COL].min() == pd.Timestamp("2025-01-01")
    assert df[config.DATE_COL].max() == pd.Timestamp("2025-10-31")


def test_contract_validation_if_present():
    try:
        df = load_validation()
    except FileNotFoundError:
        pytest.skip("validation file not found")
    validate_schema(df, "validation")
    assert len(df) == 12000
    expected_ids = {f"TE-{i:06d}" for i in range(1, 12001)}
    assert set(df["load_id"].astype(str)) == expected_ids
    assert df[config.DATE_COL].min() == pd.Timestamp("2025-11-01")
    assert df[config.DATE_COL].max() == pd.Timestamp("2025-12-31")


def test_template_matches_validation_ids_order():
    try:
        va = load_validation()
        tmpl = load_template()
    except FileNotFoundError:
        pytest.skip("required files not found")
    assert list(tmpl["load_id"].astype(str)) == list(va["load_id"].astype(str))


def test_december_template_contract():
    try:
        dec = load_december_inputs()
    except FileNotFoundError:
        pytest.skip("december file not found")
    assert len(dec) == 31
    assert list(dec.columns)[:6] == ["pickup", "delivery", "distance", "equipment", "weight", "date"]
