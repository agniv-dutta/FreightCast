from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .io import load_train, load_validation


def run_e2() -> str:
    tr = load_train()
    va = load_validation()

    tr = tr.copy()
    tr["rpm"] = tr["posted_rate"] / tr["distance"].replace(0, np.nan)
    tr["lane"] = tr["pickup"].astype(str) + "|" + tr["delivery"].astype(str)
    va = va.copy()
    va["lane"] = va["pickup"].astype(str) + "|" + va["delivery"].astype(str)

    lane_med = tr.groupby("lane")["rpm"].median().rename("lane_rpm_med")
    equip_med = tr.groupby("equipment")["rpm"].median().rename("equip_rpm_med")
    global_med = float(tr["rpm"].median())

    va2 = va.merge(lane_med, on="lane", how="left").merge(equip_med, on="equipment", how="left")
    va2["lane_rpm_med"] = va2["lane_rpm_med"].fillna(va2["equip_rpm_med"]).fillna(global_med)

    train_pick = set(tr["pickup"].astype(str).unique())
    train_del = set(tr["delivery"].astype(str).unique())
    va2["cold_city"] = (~va2["pickup"].astype(str).isin(train_pick)) | (~va2["delivery"].astype(str).isin(train_del))

    summary = {
        "n_val": int(len(va2)),
        "n_cold_city_rows": int(va2["cold_city"].sum()),
        "pct_cold_city_rows": float(100.0 * va2["cold_city"].mean()),
        "global_rpm_median": global_med,
    }
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e2_city_effect_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tbl = va2.loc[va2["cold_city"], ["load_id", "pickup", "delivery", "equipment", "distance", "lane_rpm_med"]].head(200)
    (config.PATHS.outputs_dir / "e2_cold_city_validation_sample.csv").parent.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(config.PATHS.outputs_dir / "e2_cold_city_validation_sample.csv", index=False)

    lines = [
        "# E2: City-effect surface (practical approximation)",
        "",
        "Lane/equipment median RPM from train with cold pickup/delivery flags on validation.",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "Artifacts: `reports/e2_city_effect_summary.json`, `outputs/e2_cold_city_validation_sample.csv`.",
    ]
    (out_dir / "e2_city_effect.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "e2_city_effect.md")


if __name__ == "__main__":
    print(run_e2())