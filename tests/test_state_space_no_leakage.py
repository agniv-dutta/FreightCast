import numpy as np
import pandas as pd

from freight_rate.e3_state_space import build_daily_series, _filtered_apply


def test_state_space_filtered_unchanged_when_future_altered():
    # Build a small daily series
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rng = np.random.default_rng(42)
    y = pd.Series(rng.normal(100, 5, size=len(dates)), index=dates)
    # split into train/eval
    train = y.iloc[:40]
    eval1 = y.iloc[40:50].copy()
    # get filtered features result for eval1
    res1, idx1 = _filtered_apply(train, eval1, trend="local_level")
    # alter future data after eval1
    eval2 = eval1.copy()
    eval2.iloc[-1] = 9999.0  # change last eval point (still <= eval2 range) - but better alter beyond
    # also test: append more future points and ensure earlier filtered values unchanged
    future = pd.Series(rng.normal(200, 5, size=10), index=pd.date_range("2024-02-20", periods=10, freq="D"))
    eval2_ext = pd.concat([eval1, future])
    res2, idx2 = _filtered_apply(train, eval2_ext, trend="local_level")
    # compare values on the original eval1 index region
    # find positions of eval1 dates in idx2
    common = idx1.intersection(idx2)
    # All original dates should have same filtered level
    for d in idx1:
        if d in idx2:
            i1 = list(idx1).index(d)
            i2 = list(idx2).index(d)
            assert np.isclose(res1.level[i1], res2.level[i2], atol=1e-6, rtol=1e-6), f"leakage at {d}"
 
