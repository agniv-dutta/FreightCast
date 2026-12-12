from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .io import load_train


def _sanity_assertions(tr: pd.DataFrame, preds_fn=None) -> List[str]:
    failures = []
    try:
        t = tr.copy()
        t["dist_bin"] = pd.cut(t["distance"], bins=[0, 100, 300, 600, 1200, 5000], include_lowest=True)
        g = t.groupby("dist_bin", observed=True)["posted_rate"].median()
        if len(g.dropna()) >= 3 and (g.dropna().diff().dropna() < 0).mean() > 0.5:
            failures.append("SANITY FAIL: posted_rate does not generally rise with distance.")
    except Exception as e:
        failures.append(f"SANITY CHECK ERROR (distance trend): {e}")
    try:
        means = t.groupby("equipment")["posted_rate"].mean()
        if "Reefer" in means.index and "Dry Van" in means.index and float(means["Reefer"]) < float(means["Dry Van"]) - 1e-6:
            failures.append(f"SANITY FAIL: mean Reefer ({means['Reefer']:.2f}) < mean Dry Van ({means['Dry Van']:.2f}).")
    except Exception as e:
        failures.append(f"SANITY CHECK ERROR (reefer>=dryvan): {e}")
    return failures


def _lane_slug(lane: str) -> str:
    lane = lane.lower().replace(" -> ", " to ")
    return re.sub(r"[^a-z0-9]+", "_", lane).strip("_")[:60]


def _narrative(example: int, row: pd.Series, shap_row: np.ndarray, features: list[str], pred: float) -> tuple[str, dict]:
    top = np.argsort(-np.abs(shap_row))[:3]
    drivers = []
    for idx in top:
        drivers.append({"feature": features[idx], "shap": float(shap_row[idx]), "value": float(row[features[idx]])})
    date = pd.Timestamp(row["_date"]).date().isoformat()
    text = (
        f"**Example {example} ({row['_equipment']}, dist={row['_distance']:.0f}, "
        f"weight={row['_weight']:.0f}, mi={row['_mi']:.2f}, date={date})** "
        f"predicted≈${pred:.2f}. Key drivers: "
        + "; ".join(f"{d['feature']} (SHAP {d['shap']:+.2f}, value {d['value']:.3g})" for d in drivers)
        + "."
    )
    source = {"example": example, "equipment": str(row["_equipment"]), "distance": float(row["_distance"]),
              "weight": float(row["_weight"]), "market_index": float(row["_mi"]), "date": date,
              "prediction": float(pred), "drivers": drivers}
    return text, source


def run_e7(n: int = 800) -> str:
    import shap

    out_dir = config.PATHS.reports_dir
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = joblib.load(config.PATHS.root / "artifacts" / "model_artifacts.joblib")
    cleaner, fb = artifacts["cleaner"], artifacts["feature_builder"]
    feat_cols = artifacts["feat_cols"]
    ensemble = artifacts.get("model_hgb_ensemble", [])
    model = ensemble[0].model if ensemble else artifacts["model"].model
    train = load_train().copy()
    train["date"] = pd.to_datetime(train["date"])
    cleaned = cleaner.transform(train)
    features = fb.transform(cleaned)
    X = features.reindex(columns=feat_cols, fill_value=0).fillna(0.0)
    meta_cols = ["load_id", "date", "equipment", "distance", "weight", "market_index", "quote_signal", "pickup", "delivery", "posted_rate"]
    meta = cleaned[meta_cols].reset_index(drop=True)
    frame = X.reset_index(drop=True).copy()
    frame["_equipment"] = meta.equipment
    for target, source in [("_distance", "distance"), ("_weight", "weight"), ("_mi", "market_index"), ("_qs", "quote_signal"), ("_posted", "posted_rate"), ("_date", "date"), ("_pickup", "pickup"), ("_delivery", "delivery"), ("_id", "load_id")]:
        frame[target] = meta[source].values
    frame["_lane"] = frame["_pickup"].astype(str).str.strip().str.lower() + " -> " + frame["_delivery"].astype(str).str.strip().str.lower()

    # Full training CSV counts, retaining the exact top ten and adding the requested special lane.
    counts = frame["_lane"].value_counts(sort=False).sort_values(ascending=False, kind="stable")
    selected = counts.head(10).index.tolist()
    special = "lexington -> fort wayne"
    if special not in selected:
        selected.append(special)
    rows = [{"lane": lane, "volume": int(counts.get(lane, 0)), "pickup": lane.split(" -> ", 1)[0], "delivery": lane.split(" -> ", 1)[1]} for lane in selected]
    pd.DataFrame(rows).to_csv(out_dir / "e7_lane_selection.csv", index=False)

    # Model explanations use a deterministic sample for the global summary, plus exact lane dates below.
    sample_idx = np.linspace(0, len(X) - 1, min(n, len(X)), dtype=int)
    Xsample = X.iloc[sample_idx]
    explainer = shap.TreeExplainer(model)
    sample_sv = np.asarray(explainer.shap_values(Xsample))
    if sample_sv.ndim == 3:
        sample_sv = sample_sv[0]
    mean_abs = np.mean(np.abs(sample_sv), axis=0)
    order = np.argsort(-mean_abs)[:30]
    pd.DataFrame({"feature": np.asarray(feat_cols)[order], "mean_abs_shap": mean_abs[order]}).to_csv(out_dir / "e7_global_shap.csv", index=False)

    # ICE curves are the confidence band: pointwise 10th to 90th percentile across individual rows.
    for feat, filename in [("log_distance", "log_distance"), ("weight", "weight"), ("market_index", "market_index"), ("quote_signal", "quote_signal")]:
        if feat not in X:
            continue
        xs = np.linspace(float(X[feat].quantile(.05)), float(X[feat].quantile(.95)), 20)
        curves = []
        for idx in sample_idx[:min(100, len(sample_idx))]:
            base = X.iloc[[idx]].copy()
            preds = []
            for value in xs:
                changed = base.copy(); changed.loc[:, feat] = value
                preds.append(float(np.expm1(model.predict(changed.values)[0])))
            curves.append(preds)
        curve_arr = np.asarray(curves)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xs, curve_arr.mean(axis=0), color="black", label="PDP mean")
        ax.fill_between(xs, np.percentile(curve_arr, 10, axis=0), np.percentile(curve_arr, 90, axis=0), alpha=.25, label="ICE 10–90% band")
        for curve in curve_arr[:20]: ax.plot(xs, curve, alpha=.12, color="steelblue", linewidth=.7)
        ax.set(title=f"PDP + ICE band: {feat}", xlabel=feat, ylabel="Predicted rate")
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs_dir / f"e7_pdp_band_{filename}.png", dpi=150); plt.close(fig)

    # OOF prediction series by load ID, matched to the full train rows.
    oof = pd.read_csv(config.PATHS.outputs_dir / "oof_predictions.csv")
    pred_col = next((c for c in ["pred_final_residcorr", "pred_blend_best_biascorr", "pred_blend_best", "pred_hgb_ensem3"] if c in oof), None)
    if pred_col is None:
        raise ValueError("OOF file has no supported prediction column")
    oof = oof[["load_id", pred_col]].drop_duplicates("load_id")
    frame = frame.merge(oof, left_on="_id", right_on="load_id", how="left")
    frame["_oof_resid"] = frame["_posted"] - frame[pred_col]
    lane_text = []
    for lane in selected:
        sub = frame[frame._lane == lane].sort_values("_date").copy()
        slug = _lane_slug(lane)
        valid_oof = sub.dropna(subset=[pred_col])
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(valid_oof._date, valid_oof._posted, label="actual", linewidth=1)
        ax.plot(valid_oof._date, valid_oof[pred_col], label=f"OOF {pred_col}", linewidth=1)
        ax.set(title=f"{lane} — actual vs OOF predicted (n={len(valid_oof)})", ylabel="Rate"); ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(figs_dir / f"e7_lane_timeseries_{slug}.png", dpi=130); plt.close(fig)
        # Also publish the requested slug-first spelling.
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(valid_oof._date, valid_oof._posted, label="actual", linewidth=1)
        ax.plot(valid_oof._date, valid_oof[pred_col], label="OOF prediction", linewidth=1)
        ax.set(title=f"{lane} — actual vs OOF predicted", ylabel="Rate"); ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(figs_dir / f"e7_lane_{slug}_timeseries.png", dpi=130); plt.close(fig)
        fig, ax = plt.subplots(figsize=(5, 3.5)); ax.hist(valid_oof._oof_resid.dropna(), bins=20, alpha=.8)
        ax.set(title=f"{lane} — OOF residuals", xlabel="Actual − OOF prediction", ylabel="Rows"); fig.tight_layout()
        fig.savefig(figs_dir / f"e7_lane_resid_{slug}.png", dpi=130); plt.close(fig)
        fig, ax = plt.subplots(figsize=(5, 3.5)); ax.hist(valid_oof._oof_resid.dropna(), bins=20, alpha=.8)
        ax.set(title=f"{lane} — OOF residuals", xlabel="Actual − OOF prediction", ylabel="Rows"); fig.tight_layout()
        fig.savefig(figs_dir / f"e7_lane_{slug}_resid.png", dpi=130); plt.close(fig)

        dates = sub._date.drop_duplicates().sort_values()
        if dates.empty:
            continue
        positions = sorted(set([0, (len(dates)-1)//2, len(dates)-1]))
        for pos in positions:
            dt = dates.iloc[pos]
            row_idx = sub.index[sub._date == dt][0]
            local_idx = frame.index.get_loc(row_idx)
            shap_row = np.asarray(explainer.shap_values(X.iloc[[local_idx]]))
            if shap_row.ndim == 3: shap_row = shap_row[0]
            shap_row = shap_row.reshape(-1)
            top = np.argsort(-np.abs(shap_row))[:10]
            fig, ax = plt.subplots(figsize=(7, 4))
            vals = shap_row[top]
            ax.barh([feat_cols[j] for j in top][::-1], vals[::-1], color=["#c44e52" if v < 0 else "#4c72b0" for v in vals[::-1]])
            ax.axvline(0, color="black", linewidth=.7); ax.set(title=f"SHAP drivers: {lane} on {dt.date()}", xlabel="Contribution to log prediction")
            fig.tight_layout(); fig.savefig(figs_dir / f"e7_lane_{slug}_shap_{dt.date().isoformat()}.png", dpi=140); plt.close(fig)
        lane_text.append(f"### {lane} (full-train rows: {len(sub)}, OOF rows: {len(valid_oof)})")

    # Both requested interactions, with prediction means by distance and strata.
    fig, ax = plt.subplots(figsize=(7, 4))
    frame["_dist_bin"] = pd.qcut(frame._distance, 5, duplicates="drop")
    for eq, group in frame.groupby("_equipment"):
        stats = group.groupby("_dist_bin", observed=True).agg(distance=("_distance", "median"), log_distance=("log_distance", "median"))
        ys = []
        for _, r in stats.iterrows():
            xg = X.loc[group.index].copy()
            mask = frame.loc[group.index, "_dist_bin"] == _
            xg = xg.loc[mask]
            ys.append(float(np.expm1(model.predict(xg.values).mean())))
        ax.plot(stats.distance, ys, marker="o", label=str(eq))
    ax.set(title="Equipment × distance interaction", xlabel="Distance", ylabel="Mean predicted rate"); ax.legend(); fig.tight_layout(); fig.savefig(figs_dir / "e7_interaction_equipment_distance.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4)); frame["_mi_bin"] = pd.qcut(frame._mi, 3, duplicates="drop")
    for mi_bin, group in frame.groupby("_mi_bin", observed=True):
        group = group.copy(); group["_db"] = pd.qcut(group._distance, 5, duplicates="drop")
        stats = group.groupby("_db", observed=True).agg(distance=("_distance", "median"))
        ys = [float(np.expm1(model.predict(X.loc[g.index].values).mean())) for _, g in group.groupby("_db", observed=True)]
        ax.plot(stats.distance, ys, marker="o", label=f"market index {mi_bin}")
    ax.set(title="Market index × distance interaction", xlabel="Distance", ylabel="Mean predicted rate"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs_dir / "e7_interaction_mi_distance.png", dpi=150); plt.close(fig)

    # Ten narratives are rendered only from runtime features, predictions, and SHAP values.
    narrative_idxs = np.linspace(0, len(X)-1, min(10, len(X)), dtype=int)
    narrative_x = X.iloc[narrative_idxs]
    narrative_sv = np.asarray(explainer.shap_values(narrative_x))
    if narrative_sv.ndim == 3: narrative_sv = narrative_sv[0]
    narrative_preds = np.expm1(model.predict(narrative_x.values))
    narratives, sources = [], []
    for i, idx in enumerate(narrative_idxs):
        txt, source = _narrative(i+1, frame.iloc[idx], narrative_sv[i], feat_cols, float(narrative_preds[i]))
        narratives.append(txt); sources.append(source)
    # Number tokens in prose must be attributable to these runtime source records.
    rendered_numbers = sorted(set(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", "\n".join(narratives))))
    (out_dir / "e7_narrative_values.json").write_text(json.dumps({"examples": sources, "rendered_numbers": rendered_numbers}, indent=2), encoding="utf-8")

    lines = ["# Explainability (E7)", "", "The lane time series and residuals use held-out OOF predictions joined by load ID. SHAP panels explain the saved HGB model.", "", "## Global SHAP importance", "", "| Feature | Mean absolute SHAP |", "|---|---:|"]
    lines += [f"| {feat_cols[i]} | {mean_abs[i]:.5f} |" for i in order]
    lines += ["", "## Lane deep dives", "", *lane_text, "", "## PDP, ICE bands, and interactions", "", "PDP curves show mean prediction; shaded bands show the 10th–90th percentile of row level ICE curves.", "", "## 10 worked price narratives", "", *narratives, ""]
    (out_dir / "explainability.md").write_text("\n".join(lines), encoding="utf-8")
    return str(out_dir / "explainability.md")


if __name__ == "__main__":
    print(run_e7())
