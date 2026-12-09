from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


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
