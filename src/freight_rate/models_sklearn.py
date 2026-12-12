from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


class LogLGB:
    def __init__(self, params: dict | None = None):
        self.model = None
        self.params = params or {}

    def fit(self, X, y, sample_weight=None):
        import lightgbm as lgb

        y_log = np.log1p(np.clip(np.asarray(y, dtype=float), 0, None))
        base = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbosity": -1,
        }
        base.update(self.params)
        self.model = lgb.LGBMRegressor(**base)
        try:
            self.model.fit(X, y_log, sample_weight=sample_weight)
        except TypeError:
            self.model.fit(X, y_log)
        return self

    def predict(self, X):
        pred = np.expm1(self.model.predict(X))
        return np.clip(pred, 1.0, None)


@dataclass
class LogRidge:
    alpha: float = 1.0
    model: Any = None

    def fit(self, X, y):
        y_log = np.log1p(np.clip(np.asarray(y, dtype=float), 0, None))
        self.model = Ridge(alpha=self.alpha, random_state=42)
        self.model.fit(X, y_log)
        return self

    def predict(self, X):
        pred = np.expm1(self.model.predict(X))
        return np.clip(pred, 1.0, None)


@dataclass
class LogHGB:
    max_depth: Optional[int] = 6
    learning_rate: float = 0.08
    max_iter: int = 200
    model: Any = None

    def fit(self, X, y):
        y_log = np.log1p(np.clip(np.asarray(y, dtype=float), 0, None))
        self.model = HistGradientBoostingRegressor(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            random_state=42,
        )
        self.model.fit(X, y_log)
        return self

    def predict(self, X):
        pred = np.expm1(self.model.predict(X))
        return np.clip(pred, 1.0, None)
