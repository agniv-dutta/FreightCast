from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Tuple

import numpy as np
import pandas as pd


@dataclass
class Fold:
    name: str
    train_idx: np.ndarray
    valid_idx: np.ndarray


def temporal_folds(df: pd.DataFrame, date_col: str = "date") -> list[Fold]:
    # placeholder implementation
    d = df[date_col]
    cuts = [
        ("F1", d < "2025-05-01", (d >= "2025-05-01") & (d < "2025-06-01")),
    ]
    folds: list[Fold] = []
    for name, tr, va in cuts:
        folds.append(Fold(name=name, train_idx=np.where(tr.values)[0], valid_idx=np.where(va.values)[0]))
    return folds


def evaluate(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-9, None))) * 100.0)
    return {"mae": mae, "rmse": rmse, "mape": mape}
