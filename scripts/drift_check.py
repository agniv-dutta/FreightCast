#!/usr/bin/env python3
"""Compare validation features with training PSI and verify a shifted scenario."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC_FEATURES = ("distance", "weight", "market_index", "quote_signal")
CATEGORICAL_FEATURES = ("equipment", "pickup", "delivery")
PSI_ALERT_THRESHOLD = 0.2


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = reference.dropna()
    cur = current.dropna()
    if ref.empty or cur.empty:
        return 0.0
    if pd.api.types.is_numeric_dtype(ref.dtype):
        edges = np.unique(np.quantile(ref.astype(float), np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            edges = np.array([-np.inf, np.inf])
        else:
            edges[0], edges[-1] = -np.inf, np.inf
        ref_bins = pd.cut(ref.astype(float), edges, include_lowest=True)
        cur_bins = pd.cut(cur.astype(float), edges, include_lowest=True)
        categories = ref_bins.cat.categories
        ref_counts = ref_bins.value_counts(sort=False).reindex(categories, fill_value=0).to_numpy(float)
        cur_counts = cur_bins.value_counts(sort=False).reindex(categories, fill_value=0).to_numpy(float)
    else:
        categories = sorted(set(ref.astype(str)) | set(cur.astype(str)))
        ref_counts = ref.astype(str).value_counts().reindex(categories, fill_value=0).to_numpy(float)
        cur_counts = cur.astype(str).value_counts().reindex(categories, fill_value=0).to_numpy(float)
    epsilon = 1e-6
    ref_pct = (ref_counts + epsilon) / (ref_counts.sum() + epsilon * len(ref_counts))
    cur_pct = (cur_counts + epsilon) / (cur_counts.sum() + epsilon * len(cur_counts))
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compare(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    features = {}
    for feature in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES):
        if feature in reference and feature in current:
            features[feature] = population_stability_index(reference[feature], current[feature])
    alerts = [name for name, psi in features.items() if psi >= PSI_ALERT_THRESHOLD]
    return {"rows": int(len(current)), "psi_threshold": PSI_ALERT_THRESHOLD,
            "psi_by_feature": features, "alert_features": alerts, "alert": bool(alerts),
            "exit_code": 1 if alerts else 0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path("data/raw/train_test.csv"))
    parser.add_argument("--validation", type=Path, default=Path("data/raw/validation.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/drift_run.json"))
    args = parser.parse_args()
    reference = pd.read_csv(args.reference)
    validation = pd.read_csv(args.validation)
    baseline = compare(reference, validation)

    shifted = validation.copy()
    shifted["market_index"] = pd.to_numeric(shifted["market_index"], errors="coerce") + 0.3
    shifted_result = compare(reference, shifted)
    shifted_result["deliberate_shift"] = {"feature": "market_index", "offset": 0.3}

    result = {
        "script": "scripts/drift_check.py",
        "command": f"python scripts/drift_check.py --reference {args.reference} --validation {args.validation} --output {args.output}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(reference)),
        "psi_method": "Population Stability Index using reference quantile bins for numeric features and pooled categories for categorical features.",
        "scenarios": {"validation_vs_train": baseline, "shifted_validation_vs_train": shifted_result},
        "market_index_psi_increase_after_shift": (
            shifted_result["psi_by_feature"].get("market_index", 0.0)
            - baseline["psi_by_feature"].get("market_index", 0.0)
        ),
        # Validation already contains natural city and market drift; prove the
        # injected shift raises market_index PSI further and remains alerted.
        "proof_passed": (
            shifted_result["alert"]
            and "market_index" in shifted_result["alert_features"]
            and shifted_result["psi_by_feature"].get("market_index", 0.0)
            > baseline["psi_by_feature"].get("market_index", 0.0) + 0.05
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"validation_exit_code": baseline["exit_code"], "shifted_exit_code": shifted_result["exit_code"], "proof_passed": result["proof_passed"]}))
    return 0 if result["proof_passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
