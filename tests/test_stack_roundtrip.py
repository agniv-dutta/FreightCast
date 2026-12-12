import numpy as np
import joblib
from pathlib import Path
from freight_rate.ensemble import StackedRegressor


class DummyModel:
    def __init__(self, bias=0.0):
        self.bias = bias
    def predict(self, X):
        return np.sum(X, axis=1) + self.bias


def test_stack_roundtrip_save_load_predict_equal(tmp_path):
    m1 = DummyModel(bias=1.0)
    m2 = DummyModel(bias=2.0)
    stack = StackedRegressor(
        level0=[m1, m2],
        level0_names=["m1", "m2"],
        meta_name="nnls",
        meta_model=None,
        nnls_weights=np.array([0.3, 0.7]),
    )
    X = np.random.default_rng(42).random((10, 3))
    pred_mem = stack.predict(X)
    p = tmp_path / "stack.joblib"
    stack.save(str(p))
    loaded = StackedRegressor.load(str(p))
    pred_loaded = loaded.predict(X)
    assert np.max(np.abs(pred_mem - pred_loaded)) < 1e-9
