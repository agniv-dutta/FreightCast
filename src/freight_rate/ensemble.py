from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.linear_model import Ridge


@dataclass
class StackedRegressor:
    """Stacked regressor: stores level-0 fitted models and a level-1 meta model.
    - level0: list of callables with .predict(X) -> array (already fitted on full train)
    - meta_name: str, one of {"nnls", "ridge", "lgb"}
    - meta_model: fitted meta estimator (Ridge or LGBMRegressor) or None for nnls
    - level0_names: names for OOF/meta columns
    """

    level0: List[Any] = field(default_factory=list)
    level0_names: List[str] = field(default_factory=list)
    meta_name: str = "ridge"
    meta_model: Any = None
    nnls_weights: Optional[np.ndarray] = None

    def predict_level0(self, X) -> np.ndarray:
        preds = []
        for m in self.level0:
            preds.append(np.asarray(m.predict(X), dtype=float).ravel())
        if len(preds) == 0:
            raise ValueError("No level0 models")
        return np.vstack(preds).T  # (n, n_models)

    def _meta_transform(self, X_meta: np.ndarray) -> np.ndarray:
        if self.meta_name == "nnls":
            if self.nnls_weights is None:
                raise ValueError("nnls_weights not set")
            w = np.asarray(self.nnls_weights, dtype=float).ravel()
            if w.shape[0] != X_meta.shape[1]:
                # try to broadcast or error
                raise ValueError(f"nnls weights shape {w.shape} != n_models {X_meta.shape[1]}")
            return X_meta @ w
        if self.meta_model is None:
            raise ValueError("meta_model not fitted")
        pred = self.meta_model.predict(X_meta)
        return np.asarray(pred, dtype=float).ravel()

    def predict(self, X) -> np.ndarray:
        X_meta = self.predict_level0(X)
        if self.meta_name == "nnls":
            out = self._meta_transform(X_meta)
        else:
            out = self._meta_transform(X_meta)
        return np.clip(out, 0.01, None)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "StackedRegressor":
        return joblib.load(path)


def simple_average(preds: list[np.ndarray]) -> np.ndarray:
    arr = np.vstack(preds)
    return arr.mean(axis=0)