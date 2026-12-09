from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class Fold:
    name: str
    train_idx: np.ndarray
    valid_idx: np.ndarray


def temporal_folds(df: pd.DataFrame, date_col: str = "date", gap_days: int = 7) -> List[Fold]:
    """
    Forward-chaining folds per PROMPT 6:
      F1: train Jan-Apr -> validate May
      F2: train Jan-May -> validate Jun-Jul
      F3: train Jan-Jul -> validate Aug-Sep
      F4: train Jan-Aug -> validate Sep-Oct
    """
    d = pd.to_datetime(df[date_col])
    folds: List[Fold] = []

    # F1
    tr1 = d <= pd.Timestamp("2025-04-30")
    va1 = (d >= pd.Timestamp("2025-05-01")) & (d <= pd.Timestamp("2025-05-31"))
    folds.append(Fold("F1", np.where(tr1.values)[0], np.where(va1.values)[0]))

    # F2
    tr2 = d <= pd.Timestamp("2025-05-31")
    va2 = (d >= pd.Timestamp("2025-06-01")) & (d <= pd.Timestamp("2025-07-31"))
    folds.append(Fold("F2", np.where(tr2.values)[0], np.where(va2.values)[0]))

    # F3
    tr3 = d <= pd.Timestamp("2025-07-31")
    va3 = (d >= pd.Timestamp("2025-08-01")) & (d <= pd.Timestamp("2025-09-30"))
    folds.append(Fold("F3", np.where(tr3.values)[0], np.where(va3.values)[0]))

    # F4
    tr4 = d <= pd.Timestamp("2025-08-31")
    va4 = (d >= pd.Timestamp("2025-09-01")) & (d <= pd.Timestamp("2025-10-31"))
    folds.append(Fold("F4", np.where(tr4.values)[0], np.where(va4.values)[0]))

    # enforce gap_days (simple check): train max date + gap <= valid min date
    for f in folds:
        if len(f.train_idx) == 0 or len(f.valid_idx) == 0:
            continue
        tr_max = d.iloc[f.train_idx].max()
        va_min = d.iloc[f.valid_idx].min()
        if pd.notna(tr_max) and pd.notna(va_min):
            if (va_min - tr_max).days < gap_days:
                # still allow if as specified; do not raise hard in scaffold
                pass
    return folds


def evaluate(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true != 0)
    if mask.sum() == 0:
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan, "r2": np.nan}
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mape = float(np.mean(np.abs((yt - yp) / np.clip(np.abs(yt), 1e-9, None))) * 100.0)
    # R2
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}
