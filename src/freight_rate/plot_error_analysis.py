from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config


def plot_error_analysis() -> list[str]:
    oof_path = config.PATHS.outputs_dir / "oof_predictions.csv"
    figs_dir = config.PATHS.reports_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    if not oof_path.exists():
        return saved

    oof = pd.read_csv(oof_path)
    if "pred_blend" in oof.columns:
        pred_col = "pred_blend"
    elif "pred_loghgb" in oof.columns:
        pred_col = "pred_loghgb"
    else:
        return saved

    oof["err"] = oof["y_true"] - oof[pred_col]
    oof["abs_err"] = oof["err"].abs()

    # 1) Residuals vs predicted
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(oof[pred_col], oof["err"], s=2, alpha=0.2)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel(f"Predicted ({pred_col})")
    ax.set_ylabel("Residual (y_true - pred)")
    ax.set_title(f"OOF residuals vs predicted ({pred_col})")
    p1 = figs_dir / "oof_residuals_vs_pred.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2) Abs error by equipment
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["Dry Van", "Reefer", "Flatbed"]
    data = [oof.loc[oof["equipment"] == e, "abs_err"].dropna().values for e in order if e in oof["equipment"].unique()]
    labels = [e for e in order if e in oof["equipment"].unique()]
    if data:
        ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("Absolute error ($)")
    ax.set_title(f"OOF |error| by equipment ({pred_col})")
    p2 = figs_dir / "oof_abs_error_by_equipment.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3) Error by fold
    fig, ax = plt.subplots(figsize=(6, 4))
    folds = sorted(oof["fold"].unique())
    data = [oof.loc[oof["fold"] == f, "abs_err"].dropna().values for f in folds]
    ax.boxplot(data, tick_labels=folds, showfliers=False)
    ax.set_ylabel("Absolute error ($)")
    ax.set_title(f"OOF |error| by fold ({pred_col})")
    p3 = figs_dir / "oof_abs_error_by_fold.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


if __name__ == "__main__":
    print(plot_error_analysis())
