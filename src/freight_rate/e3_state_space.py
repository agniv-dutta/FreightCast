from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train
from .validation import evaluate, temporal_folds


@dataclass
class SSResult:
    level: np.ndarray
    slope: np.ndarray
    forecast1: np.ndarray
    innovation: np.ndarray
    filtered_var: np.ndarray


def _fit_uc_daily(series: pd.Series, trend: str) -> UnobservedComponents:
    # series indexed by date, values float
    if trend == "local_linear_trend":
        model = UnobservedComponents(series, level="local linear trend")
    else:
        model = UnobservedComponents(series, level="local level")
    res = model.fit(disp=False, maxiter=200)
    return res


def filtered_features_uc(train_series: pd.Series, eval_series: pd.Series, trend: str) -> SSResult:
    """
    Fit UC on train_series (daily, indexed by date). Then filter/evaluate over train_series union context?
    Strict rule: refit params on training dates only, then run filter forward through validation dates
    (filtering needs only features/observations up to t; we must not use future labels beyond t in fitting).
    So fit on train_series only; to produce filtered states for eval dates, we append eval observations
    but the model parameters were learned from train only. That is the correct walk-forward style for params.
    """
    # Fit params on train only
    res = _fit_uc_daily(train_series.dropna(), trend=trend)
    # Now get filtered states over the combined index in order: train + eval (eval appended) to get filtered through eval
    combined = pd.concat([train_series, eval_series]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    # Run filter using fitted params by applying to new data: use filter_results via smooth? No. Easier: refit-free filtering not trivial in statsmodels.
    # Alternative: append eval values and call get_prediction/filter on combined? But params were fit on train only in effect? No: res was fit on train_series only.
    # statsmodels: res.apply(combined) gives filtered results on combined using same params.
    fres = res.apply(combined, refit=False)
    # filtered state
    states = fres.states.filtered  # shape (T, k_states)
    # For local level: k=1 (level). local linear trend: k=2 (level, slope)
    level = states[:, 0].copy()
    if states.shape[1] > 1:
        slope = states[:, 1].copy()
    else:
        slope = np.zeros_like(level)
    # one-step-ahead forecast of observation: level_t|t-1 approx level_{t-1} + slope_{t-1} for local linear trend
    # forecast1[t] = E[y_t | y_{:t-1}] = level_{t|t-1}
    pred = fres.forecasts  # forecasts of observed
    forecast1 = pred[0, :].copy() if pred.ndim == 2 else pred.copy()
    obs = combined.values.astype(float)
    innovation = obs - forecast1
    # filtered variance of observation? use forecasts_error_cov
    try:
        fecov = fres.forecasts_error_cov  # (1,1,T)
        fvar = np.array([float(fecov[0, 0, i]) for i in range(len(obs))])
    except Exception:
        fvar = np.full(len(obs), np.nan)
    out = SSResult(level=level, slope=slope, forecast1=forecast1, innovation=innovation, filtered_var=fvar)
    return out, combined.index


def build_daily_series(df: pd.DataFrame, col: str) -> pd.Series:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    g = d.groupby("date")[col].median().sort_index()
    # fill missing days by ffill then bfill
    full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    g = g.reindex(full_idx).ffill().bfill()
    g.index.name = "date"
    return g


def make_ss_features_for_frame(df: pd.DataFrame, train_daily_mi: pd.Series, train_daily_qs: pd.Series,
                               trend: str) -> pd.DataFrame:
    """
    For each row in df (has date), compute SS features using filtered states from models fit on train_daily_* only.
    We compute filtered over full range of (train union df dates) by applying fitted res; then map by date.
    """
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    # build eval daily for the needed dates
    eval_dates = pd.DatetimeIndex(sorted(d["date"].unique()))
    # market_index eval series
    eval_mi = d.groupby("date")["market_index"].median().reindex(eval_dates).ffill().bfill()
    eval_qs = d.groupby("date")["quote_signal"].median().reindex(eval_dates).ffill().bfill()
    # get filtered on combined
    try:
        (res_mi, idx_mi) = _filtered_apply(train_daily_mi, eval_mi, trend)
        (res_qs, idx_qs) = _filtered_apply(train_daily_qs, eval_qs, trend)
    except Exception:
        # fallback: zeros
        out = d[["load_id", "date"]].copy() if "load_id" in d.columns else d[["date"]].copy()
        out["ss_mi_level"] = 0.0
        out["ss_mi_slope"] = 0.0
        out["ss_mi_forecast1"] = 0.0
        out["ss_mi_innov"] = 0.0
        out["ss_mi_fvar"] = 0.0
        out["ss_qs_level"] = 0.0
        out["ss_qs_slope"] = 0.0
        out["ss_qs_forecast1"] = 0.0
        out["ss_qs_innov"] = 0.0
        out["ss_qs_fvar"] = 0.0
        return out.drop(columns=["date"])
    # map by date
    mi_map = pd.DataFrame({
        "date": idx_mi,
        "ss_mi_level": res_mi.level,
        "ss_mi_slope": res_mi.slope,
        "ss_mi_forecast1": res_mi.forecast1,
        "ss_mi_innov": res_mi.innovation,
        "ss_mi_fvar": res_mi.filtered_var,
    })
    qs_map = pd.DataFrame({
        "date": idx_qs,
        "ss_qs_level": res_qs.level,
        "ss_qs_slope": res_qs.slope,
        "ss_qs_forecast1": res_qs.forecast1,
        "ss_qs_innov": res_qs.innovation,
        "ss_qs_fvar": res_qs.filtered_var,
    })
    out = d.merge(mi_map, on="date", how="left").merge(qs_map, on="date", how="left")
    drop_cols = ["date"]
    if "load_id" in out.columns:
        pass
    for c in ["ss_mi_level", "ss_mi_slope", "ss_mi_forecast1", "ss_mi_innov", "ss_mi_fvar",
              "ss_qs_level", "ss_qs_slope", "ss_qs_forecast1", "ss_qs_innov", "ss_qs_fvar"]:
        if c in out.columns:
            out[c] = out[c].fillna(0.0)
    # keep only ss cols + id if present
    keep = [c for c in out.columns if c.startswith("ss_")]
    if "load_id" in out.columns:
        keep = ["load_id"] + keep
    return out[keep]


def _filtered_apply(train_series: pd.Series, eval_daily: pd.Series, trend: str) -> Tuple[SSResult, pd.DatetimeIndex]:
    res_fit = _fit_uc_daily(train_series.dropna(), trend=trend)
    combined = pd.concat([train_series, eval_daily]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    fres = res_fit.apply(combined, refit=False)
    states = fres.states.filtered
    if isinstance(states, pd.DataFrame):
        lvl = states.iloc[:, 0].to_numpy(dtype=float)
        slp = states.iloc[:, 1].to_numpy(dtype=float) if states.shape[1] > 1 else np.zeros_like(lvl)
    else:
        lvl = np.asarray(states)[:, 0].copy()
        slp = np.asarray(states)[:, 1].copy() if np.asarray(states).shape[1] > 1 else np.zeros_like(lvl)
    level = lvl
    slope = slp
    pred = fres.forecasts
    if isinstance(pred, pd.DataFrame):
        forecast1 = pred.iloc[0, :].to_numpy(dtype=float) if pred.shape[0] >= 1 else pred.to_numpy(dtype=float).ravel()
    else:
        forecast1 = pred[0, :].copy() if getattr(pred, "ndim", 1) == 2 else np.asarray(pred).copy()
    obs = combined.values.astype(float)
    innovation = obs - forecast1
    try:
        fecov = fres.forecasts_error_cov
        if isinstance(fecov, pd.DataFrame):
            fvar = np.diag(fecov.to_numpy(dtype=float)) if fecov.shape[0] == fecov.shape[1] else fecov.iloc[0].to_numpy(dtype=float)
        else:
            fvar = np.array([float(fecov[0, 0, i]) for i in range(len(obs))])
    except Exception:
        fvar = np.full(len(obs), np.nan)
    ssr = SSResult(level=level, slope=slope, forecast1=forecast1, innovation=innovation, filtered_var=np.nan_to_num(np.asarray(fvar, dtype=float).ravel()[: len(obs)], nan=0.0))
    # ensure lengths match
    n = len(obs)
    if len(ssr.level) != n:
        ssr.level = np.resize(ssr.level, n)
        ssr.slope = np.resize(ssr.slope, n)
        ssr.forecast1 = np.resize(ssr.forecast1, n)
        ssr.innovation = np.resize(ssr.innovation, n)
        ssr.filtered_var = np.resize(ssr.filtered_var, n)
    return ssr, combined.index


def ema_features_for_frame(df: pd.DataFrame, alpha: float = 0.3) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    # compute ema on train-like daily built from df context? For ablation we compute per-fold in CV; here simple global daily ema
    for col, prefix in [("market_index", "ema_mi"), ("quote_signal", "ema_qs")]:
        daily = d.groupby("date")[col].median().sort_index()
        full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(full_idx).ffill().bfill()
        ema = daily.ewm(alpha=alpha, adjust=False).mean()
        mmap = ema.to_dict()
        d[f"{prefix}_level"] = d["date"].map(mmap).fillna(0.0)
    keep = [c for c in d.columns if c.startswith("ema_")]
    if "load_id" in d.columns:
        keep = ["load_id"] + keep
    return d[keep]


def run_e3_ablation() -> str:
    df = load_train().copy()
    df["date"] = pd.to_datetime(df["date"])
    folds = temporal_folds(df, date_col=config.DATE_COL, gap_days=7)
    rows = []
    for fold in folds:
        tr = df.iloc[fold.train_idx].copy()
        va = df.iloc[fold.valid_idx].copy()
        if len(va) == 0:
            continue
        # EMA baseline features merged into a quick model eval: use simple HGB on basic feats? Or evaluate SS as added features proxy.
        # We evaluate by training a small model on (base numeric features subset) + SS features vs EMA features.
        cleaner = Cleaner().fit(tr)
        trc = cleaner.transform(tr)
        vac = cleaner.transform(va)
        fb = FeatureBuilder().fit(trc)
        Xtr_base = fb.transform(trc)
        Xva_base = fb.transform(vac)
        feat_cols = [c for c in Xtr_base.columns if np.issubdtype(Xtr_base[c].dtype, np.number)]
        Xtrb = Xtr_base[feat_cols].fillna(0.0).values
        Xvab = Xva_base[feat_cols].fillna(0.0).values
        ytr = trc[config.TARGET_COL].astype(float).values
        yva = vac[config.TARGET_COL].astype(float).values
        from sklearn.ensemble import HistGradientBoostingRegressor
        # baseline: base only
        m0 = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.1, max_iter=150, random_state=42)
        m0.fit(Xtrb, np.log1p(np.clip(ytr, 0, None)))
        p0 = np.clip(np.expm1(m0.predict(Xvab)), 0.01, None)
        e0 = evaluate(yva, p0)
        rows.append({"fold": fold.name, "variant": "base_only", **e0})
        # EMA
        try:
            ema_tr = ema_features_for_frame(trc)
            ema_va = ema_features_for_frame(vac)
            # merge
            Xtr_e = np.hstack([Xtrb, trc.reset_index().merge(ema_tr, on="load_id", how="left")[ [c for c in ema_tr.columns if c.startswith("ema_")] ].fillna(0.0).values]) if "load_id" in trc.columns else Xtrb
            Xva_e = np.hstack([Xvab, vac.reset_index().merge(ema_va, on="load_id", how="left")[ [c for c in ema_va.columns if c.startswith("ema_")] ].fillna(0.0).values]) if "load_id" in vac.columns else Xvab
        except Exception:
            Xtr_e, Xva_e = Xtrb, Xvab
        m1 = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.1, max_iter=150, random_state=42)
        m1.fit(Xtr_e, np.log1p(np.clip(ytr, 0, None)))
        p1 = np.clip(np.expm1(m1.predict(Xva_e)), 0.01, None)
        e1 = evaluate(yva, p1)
        rows.append({"fold": fold.name, "variant": "base+EMA", **e1})
        # Kalman local level
        try:
            tr_daily_mi = build_daily_series(tr, "market_index")
            tr_daily_qs = build_daily_series(tr, "quote_signal")
            ss_tr_ll = make_ss_features_for_frame(trc, tr_daily_mi, tr_daily_qs, trend="local_level")
            ss_va_ll = make_ss_features_for_frame(vac, tr_daily_mi, tr_daily_qs, trend="local_level")
            ss_cols = [c for c in ss_tr_ll.columns if c.startswith("ss_")]
            Xtr_ll = np.hstack([Xtrb, ss_tr_ll[ss_cols].fillna(0.0).values])
            Xva_ll = np.hstack([Xvab, ss_va_ll[ss_cols].fillna(0.0).values])
        except Exception:
            Xtr_ll, Xva_ll = Xtrb, Xvab
        m2 = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.1, max_iter=150, random_state=42)
        m2.fit(Xtr_ll, np.log1p(np.clip(ytr, 0, None)))
        p2 = np.clip(np.expm1(m2.predict(Xva_ll)), 0.01, None)
        e2 = evaluate(yva, p2)
        rows.append({"fold": fold.name, "variant": "base+Kalman_level", **e2})
        # Kalman local linear trend
        try:
            ss_tr_lt = make_ss_features_for_frame(trc, tr_daily_mi, tr_daily_qs, trend="local_linear_trend")
            ss_va_lt = make_ss_features_for_frame(vac, tr_daily_mi, tr_daily_qs, trend="local_linear_trend")
            ss_cols2 = [c for c in ss_tr_lt.columns if c.startswith("ss_")]
            Xtr_lt = np.hstack([Xtrb, ss_tr_lt[ss_cols2].fillna(0.0).values])
            Xva_lt = np.hstack([Xvab, ss_va_lt[ss_cols2].fillna(0.0).values])
        except Exception:
            Xtr_lt, Xva_lt = Xtrb, Xvab
        m3 = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.1, max_iter=150, random_state=42)
        m3.fit(Xtr_lt, np.log1p(np.clip(ytr, 0, None)))
        p3 = np.clip(np.expm1(m3.predict(Xva_lt)), 0.01, None)
        e3 = evaluate(yva, p3)
        rows.append({"fold": fold.name, "variant": "base+Kalman_level_trend", **e3})

    out = pd.DataFrame(rows)
    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "e3_kalman_ablation.csv", index=False)
    # decide keep Kalman?
    latest = out[out["fold"] == sorted(out["fold"].unique())[-1]] if len(out) else out
    best_variant = None
    if len(latest):
        best_variant = latest.sort_values("mae").iloc[0]["variant"]
    summary = {
        "best_on_latest_fold": best_variant,
        "note": "Keep Kalman variant only if it wins on most recent fold; otherwise code kept but default off (recorded).",
        "rows": len(out),
    }
    (out_dir / "e3_kalman_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return str(out_dir / "e3_kalman_ablation.csv")


if __name__ == "__main__":
    print(run_e3_ablation())
