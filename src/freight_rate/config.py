from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


SEED: int = 42
Q50_BLEND_DECISION = "PENDING"
USE_Q50_BLEND = False


@dataclass(frozen=True)
class Paths:
    root: Path
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    outputs_dir: Path
    reports_dir: Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_paths() -> Paths:
    root = project_root()
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    outputs_dir = root / "outputs"
    reports_dir = root / "reports"
    return Paths(
        root=root,
        data_dir=data_dir,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        outputs_dir=outputs_dir,
        reports_dir=reports_dir,
    )


PATHS = get_paths()

# File name resolution: allow both hyphen/underscore variants
TRAIN_CANDIDATES = ("train_test.csv", "train-test.csv")
VALIDATION_CANDIDATES = ("validation.csv",)
DECEMBER_CANDIDATES = ("december-chart-inputs.csv", "december_chart_inputs.csv")


def resolve_file(candidates: tuple[str, ...], base_dir: Path | None = None) -> Path:
    base = base_dir or PATHS.raw_dir
    for name in candidates:
        p = base / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"None of the candidate files found in {base}: {', '.join(candidates)}"
    )


TRAIN_PATH = resolve_file(TRAIN_CANDIDATES)
VALIDATION_PATH = resolve_file(VALIDATION_CANDIDATES)
DECEMBER_PATH = resolve_file(DECEMBER_CANDIDATES)

ID_COL = "load_id"
TARGET_COL = "posted_rate"
DATE_COL = "date"

CAT_COLS = ["equipment", "pickup", "delivery"]
NUM_COLS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
]

# Columns for December fixed-input chart (from score.py contract)
DECEMBER_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]
