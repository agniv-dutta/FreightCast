from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from . import config


Kind = Literal["train", "validation", "december"]


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if config.DATE_COL in df.columns:
        df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL], errors="coerce")
    return df


def load_train(path: Path | None = None) -> pd.DataFrame:
    p = path or config.TRAIN_PATH
    df = _read_csv(p)
    return df


def load_validation(path: Path | None = None) -> pd.DataFrame:
    p = path or config.VALIDATION_PATH
    df = _read_csv(p)
    return df


def load_december_inputs(path: Path | None = None) -> pd.DataFrame:
    p = path or config.DECEMBER_PATH
    df = _read_csv(p)
    if config.DATE_COL in df.columns:
        df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL], errors="coerce")
    return df


def load_template(path: Path | None = None) -> pd.DataFrame:
    base = config.PATHS.root
    candidates = [
        base / "validation-predictions-template.csv",
        base / "validation_predictions_template.csv",
        base / "data" / "raw" / "validation-predictions-template.csv",
        base / "data" / "raw" / "validation_predictions_template.csv",
    ]
    for c in candidates:
        if c.exists():
            return pd.read_csv(c)
    raise FileNotFoundError("Could not find validation predictions template file.")


def validate_schema(df: pd.DataFrame, kind: Kind) -> None:
    required_common = [
        config.ID_COL,
        "pickup",
        "delivery",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "equipment",
        "weight",
        config.DATE_COL,
        "market_index",
        "quote_signal",
    ]
    if kind == "train":
        required = required_common + [config.TARGET_COL]
    elif kind == "validation":
        required = required_common
    elif kind == "december":
        required = ["pickup", "delivery", "distance", "equipment", "weight", config.DATE_COL, "predicted_rate"]
    else:
        raise ValueError(f"Unknown kind: {kind}")

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for {kind}: {missing}")

    if kind in ("train", "validation"):
        if df[config.ID_COL].duplicated().any():
            raise ValueError(f"Duplicate {config.ID_COL} found in {kind} data")
        if df["equipment"].dtype == object or str(df["equipment"].dtype).startswith("object") or True:
            unknown = set(df["equipment"].dropna().astype(str).unique()) - {"Dry Van", "Reefer", "Flatbed"}
            if unknown:
                raise ValueError(f"Unknown equipment values: {unknown}")
        # non-finite lat/lon/distance
        for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"]:
            if df[col].isna().any():
                raise ValueError(f"NaN found in {col} for {kind}")
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise ValueError(f"{col} must be numeric for {kind}")


def data_report(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "null_counts": {c: int(df[c].isna().sum()) for c in df.columns},
    }


if __name__ == "__main__":
    try:
        tr = load_train()
        validate_schema(tr, "train")
        print("TRAIN:", data_report(tr))
    except Exception as e:
        print("TRAIN load error:", e)
    try:
        va = load_validation()
        validate_schema(va, "validation")
        print("VALIDATION:", data_report(va))
    except Exception as e:
        print("VALIDATION load error:", e)
    try:
        dec = load_december_inputs()
        print("DECEMBER:", data_report(dec))
    except Exception as e:
        print("DECEMBER load error:", e)
