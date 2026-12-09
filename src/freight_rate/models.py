from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BaselineModel:
    kind: str = "global_median"

    def fit(self, X, y):
        self.median_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.median_, dtype=float)
