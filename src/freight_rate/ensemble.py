from __future__ import annotations

import numpy as np


def simple_average(preds: list[np.ndarray]) -> np.ndarray:
    arr = np.vstack(preds)
    return arr.mean(axis=0)
