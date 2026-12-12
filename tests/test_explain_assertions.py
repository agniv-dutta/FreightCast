import pandas as pd
import numpy as np
from freight_rate.e7_explainability_pack import _sanity_assertions


def test_sanity_assertions_detects_bad_data():
    # Construct data where reefer mean < dry van mean => should fail
    df = pd.DataFrame({
        "distance": [100, 200, 300, 400, 500, 600],
        "posted_rate": [100, 120, 140, 160, 180, 200],
        "equipment": ["Dry Van", "Dry Van", "Dry Van", "Reefer", "Reefer", "Reefer"],
    })
    # reefer means 180 < 140? no wait: Reefer rows are 160,180,200 mean 180; Dry Van 100,120,140 mean 120 => ok
    # make reefer cheap
    df2 = pd.DataFrame({
        "distance": [100, 200, 300, 400, 500, 600],
        "posted_rate": [100, 200, 300, 50, 60, 70],
        "equipment": ["Dry Van", "Dry Van", "Dry Van", "Reefer", "Reefer", "Reefer"],
    })
    fails = _sanity_assertions(df2, None)
    assert any("Reefer" in f and "SANITY FAIL" in f for f in fails), f"Expected Reefer<DryVan sanity failure, got: {fails}"
