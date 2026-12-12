import numpy as np
from freight_rate.e6_quantiles import enforce_monotone_quantiles


def test_quantile_monotone_no_crossing():
    p10 = np.array([10.0, 5.0, 100.0])
    p50 = np.array([9.0, 6.0, 90.0])  # crossing at first (9<10), third (90<100)
    p90 = np.array([8.0, 7.0, 80.0])
    p10s, p50s, p90s, cr = enforce_monotone_quantiles(p10, p50, p90)
    assert cr > 0
    assert np.all(p10s <= p50s)
    assert np.all(p50s <= p90s)
    assert np.all(p10s <= p90s)
