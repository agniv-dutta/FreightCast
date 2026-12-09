from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


class FeatureBuilder:
    def __init__(self):
        self.fitted_ = False
        self.feature_cols_: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        # learn nothing heavy for now; keep API
        _ = self.transform(df)
        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        # core
        out["log_distance"] = np.log1p(df["distance"].clip(lower=0).astype(float))
        out["distance"] = df["distance"].astype(float)
        out["distance_sq"] = out["distance"] ** 2
        # haversine ratio if present
        if "distance_haversine_ratio" in df.columns:
            out["distance_haversine_ratio"] = df["distance_haversine_ratio"].astype(float)
        else:
            out["distance_haversine_ratio"] = 1.19
        out["log_weight"] = np.log1p(df["weight"].fillna(df["weight"].median()).astype(float))
        out["weight_pct_of_cap"] = df["weight"].astype(float) / 47500.0
        out["weight"] = df["weight"].astype(float)
        # market
        out["market_index"] = df["market_index"].astype(float) if "market_index" in df.columns else 0.0
        out["quote_signal"] = df["quote_signal"].astype(float) if "quote_signal" in df.columns else 0.0
        # equipment dummies (simple)
        for eq in ["Dry Van", "Reefer", "Flatbed"]:
            out[f"equip_{eq.replace(' ', '_')}"] = (df["equipment"].astype(str) == eq).astype(int)
        # calendar minimal
        if config.DATE_COL in df.columns:
            dt = pd.to_datetime(df[config.DATE_COL])
            out["day_of_week"] = dt.dt.dayofweek.astype(int)
            out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
        else:
            out["day_of_week"] = 0
            out["is_weekend"] = 0

        self.feature_cols_ = list(out.columns)
        return out
