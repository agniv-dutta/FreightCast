from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .io import load_train, load_validation
from .eda import haversine_miles


def make_figures() -> list[str]:
    figs_dir = config.PATHS.reports_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    tr = load_train()
    va = load_validation()

    # 1) rows per month (train)
    tr2 = tr.copy()
    tr2["month"] = pd.to_datetime(tr2["date"]).dt.to_period("M").astype(str)
    fig, ax = plt.subplots(figsize=(8, 3))
    tr2.groupby("month").size().plot(kind="bar", ax=ax, color="#2a6f6f")
    ax.set_title("Train rows per month")
    ax.set_ylabel("rows")
    p = figs_dir / "eda_train_rows_by_month.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 2) rate per mile by equipment (train)
    tr2["rpm"] = tr2["posted_rate"] / tr2["distance"].replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(6, 4))
    tr2.boxplot(column="rpm", by="equipment", ax=ax, showfliers=False)
    ax.set_title("Rate per mile by equipment (train)")
    fig.suptitle("")
    ax.set_ylabel("$/mi")
    p = figs_dir / "eda_rpm_by_equipment.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 3) distance/haversine ratio
    hv = haversine_miles(tr["pickup_lat"], tr["pickup_lon"], tr["delivery_lat"], tr["delivery_lon"])
    ratio = tr["distance"] / np.where(hv <= 0, np.nan, hv)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(ratio.dropna(), bins=60, color="#4c78a8", alpha=0.8)
    ax.axvline(1.05, color="red", linestyle="--", label="1.05")
    ax.axvline(1.4, color="red", linestyle="--", label="1.4")
    ax.set_title("Train distance/haversine ratio")
    ax.legend()
    p = figs_dir / "eda_distance_ratio_hist.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 4) target distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(tr["posted_rate"], bins=80, color="#f58518", alpha=0.8)
    ax.set_title("Train posted_rate distribution")
    ax.set_xlabel("posted_rate")
    p = figs_dir / "eda_posted_rate_hist.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 5) equipment counts (train)
    fig, ax = plt.subplots(figsize=(5, 3))
    tr["equipment"].value_counts().plot(kind="bar", ax=ax, color="#54a24b")
    ax.set_title("Train equipment counts")
    ax.set_ylabel("count")
    p = figs_dir / "eda_equipment_counts.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 6) train vs val rows by month (combined view)
    va2 = va.copy()
    va2["month"] = pd.to_datetime(va2["date"]).dt.to_period("M").astype(str)
    trm = tr2.groupby("month").size().rename("train")
    vam = va2.groupby("month").size().rename("validation")
    both = pd.concat([trm, vam], axis=1).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(8, 3))
    both.plot(kind="bar", ax=ax)
    ax.set_title("Rows by month (train vs validation)")
    ax.set_ylabel("rows")
    p = figs_dir / "eda_rows_by_month_train_val.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    return saved


if __name__ == "__main__":
    print(make_figures())
