from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from . import config


@dataclass
class Cleaner:
    equipment_weight_median_: dict | None = field(default=None, repr=False)

    def fit(self, df: pd.DataFrame) -> "Cleaner":
        w = df["weight"].copy()
        neg = w < 0
        w = w.mask(neg, -w)
        tmp = df[["equipment"]].copy()
        tmp["_w"] = w
        med = tmp.groupby("equipment")["_w"].median().to_dict()
        self.equipment_weight_median_ = med
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        # weight cleaning
        out["weight_was_negative"] = out["weight"] < 0
        out["weight"] = out["weight"].mask(out["weight"] < 0, -out["weight"])
        out["weight_missing"] = out["weight"].isna()
        if self.equipment_weight_median_ is not None:
            for eq, m in self.equipment_weight_median_.items():
                mask = out["weight_missing"] & (out["equipment"].astype(str) == str(eq))
                out.loc[mask, "weight"] = float(m)
        # global fallback if still missing
        if out["weight"].isna().any():
            out["weight"] = out["weight"].fillna(float(out["weight"].median()))
        out["weight_at_cap"] = out["weight"] == 47500.0

        # market_index missing flag + impute
        out["market_index_missing"] = out["market_index"].isna() if "market_index" in out.columns else False
        if config.DATE_COL in out.columns and "market_index" in out.columns:
            daily_med = out.groupby(config.DATE_COL)["market_index"].transform("median")
            out["market_index"] = out["market_index"].fillna(daily_med)
        if "market_index" in out.columns:
            out["market_index"] = out["market_index"].fillna(float(out["market_index"].median()))

        # distance anomaly
        out["distance_raw"] = out["distance"] if "distance" in out.columns else np.nan

        def haversine(lat1, lon1, lat2, lon2):
            R = 6371.0
            lat1 = np.asarray(lat1, dtype=float)
            lon1 = np.asarray(lon1, dtype=float)
            lat2 = np.asarray(lat2, dtype=float)
            lon2 = np.asarray(lon2, dtype=float)
            p1 = np.radians(lat1)
            p2 = np.radians(lat2)
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            a = np.sin(dlat / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2.0) ** 2
            c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            return R * c * 0.621371

        if all(c in out.columns for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"]):
            hv = haversine(out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"])
            hv_safe = np.where(hv <= 0, np.nan, hv)
            ratio = out["distance"].astype(float) / hv_safe
            out["is_distance_anomaly"] = (ratio < 1.05) | (ratio > 1.4)
            out["haversine_miles"] = hv
            out["distance_haversine_ratio"] = ratio
        else:
            out["is_distance_anomaly"] = False

        return out


OutlierMode = Literal["keep", "drop_outliers", "downweight_outliers"]


def select_training_rows(df: pd.DataFrame, mode: OutlierMode = "keep") -> tuple[pd.DataFrame, pd.Series | None]:
    if config.TARGET_COL not in df.columns:
        return df, None
    if mode == "keep":
        return df, None
    # placeholder: keep all for now
    return df, None
