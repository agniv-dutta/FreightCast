from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import config
from .cleaning import Cleaner
from .features import FeatureBuilder
from .io import load_train, load_validation
from .validation import evaluate, temporal_folds


QUANTILE_LEVELS = (0.1, 0.5, 0.9)
DISTANCE_BUCKETS = (0.0, 250.0, 500.0, 1000.0, 2000.0, np.inf)
DISTANCE_BUCKET_LABELS = ("0-250", "250-500", "500-1000", "1000-2000", "2000+")
# A small conservative calibration guard band compensates for temporal drift.
CQR_CALIBRATION_COVERAGE = 0.82


def pinball_loss(y_true, y_pred, alpha: float) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def enforce_monotone_quantiles(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, float]:
    """Sort per row to fix crossing; return (p10,p50,p90), crossing_rate."""
    stacked = np.vstack([p10, p50, p90]).T
    crossing = np.mean((stacked[:, 1] < stacked[:, 0]) | (stacked[:, 2] < stacked[:, 1]))
    stacked.sort(axis=1)
    return stacked[:, 0], stacked[:, 1], stacked[:, 2], float(crossing)


def _num_feats(dfX: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in dfX.columns if np.issubdtype(dfX[c].dtype, np.number)]
    return dfX[cols].fillna(0.0)


def _fit_catboost_quantiles(
    X: np.ndarray,
    y: np.ndarray,
    alphas: Sequence[float] = QUANTILE_LEVELS,
) -> dict[float, object]:
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError("CatBoost is required for the E6 quantile experiments") from exc

    models = {}
    for alpha in alphas:
        model = CatBoostRegressor(
            loss_function=f"Quantile:alpha={alpha}",
            iterations=300,
            learning_rate=0.05,
            depth=8,
            random_seed=config.SEED,
            thread_count=max(1, min(4, os.cpu_count() or 1)),
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(X, y)
        models[float(alpha)] = model
    return models


def _predict_quantiles(models: dict[float, object], X: np.ndarray) -> dict[float, np.ndarray]:
    return {
        alpha: np.clip(np.asarray(model.predict(X), dtype=float), 0.01, None)
        for alpha, model in models.items()
    }


def cqr_adjustment(
    y_calibration: np.ndarray,
    lower_calibration: np.ndarray,
    upper_calibration: np.ndarray,
    target_coverage: float = 0.80,
) -> float:
    """Return the finite-sample split-conformal CQR adjustment."""
    y = np.asarray(y_calibration, dtype=float)
    lower = np.asarray(lower_calibration, dtype=float)
    upper = np.asarray(upper_calibration, dtype=float)
    if not (len(y) == len(lower) == len(upper)) or not len(y):
        raise ValueError("CQR calibration arrays must be non-empty and have equal lengths")
    if not 0.0 < target_coverage < 1.0:
        raise ValueError("target_coverage must be between zero and one")
    scores = np.maximum(lower - y, y - upper)
    rank = min(len(scores), math.ceil((len(scores) + 1) * target_coverage))
    return float(np.partition(scores, rank - 1)[rank - 1])


def apply_cqr(
    lower: np.ndarray, upper: np.ndarray, adjustment: float
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return lower - adjustment, upper + adjustment


def _make_fold_features(
    train: pd.DataFrame, evaluation: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, list[str]]:
    cleaner = Cleaner().fit(train)
    train_clean = cleaner.transform(train)
    evaluation_clean = cleaner.transform(evaluation)
    feature_builder = FeatureBuilder().fit(train_clean)
    train_features = _num_feats(feature_builder.transform(train_clean))
    evaluation_features = feature_builder.transform(evaluation_clean)
    for column in train_features.columns:
        if column not in evaluation_features.columns:
            evaluation_features[column] = 0.0
    X_train = train_features.to_numpy(dtype=float)
    X_evaluation = evaluation_features[train_features.columns].fillna(0.0).to_numpy(dtype=float)
    y_train = train_clean[config.TARGET_COL].astype(float).to_numpy()
    y_evaluation = evaluation_clean[config.TARGET_COL].astype(float).to_numpy()
    return (
        X_train,
        X_evaluation,
        y_train,
        evaluation_clean,
        train_clean,
        list(train_features.columns),
    )


def _fit_blend_base_models(X: np.ndarray, y: np.ndarray) -> dict[str, object]:
    from .cv_train import HAS_LGB, LogLGB, _fit_hgb_ensemble
    from .models_sklearn import LogRidge

    models: dict[str, object] = {
        "ridge": LogRidge(alpha=1.0).fit(X, y),
        "hgb": _fit_hgb_ensemble(
            X,
            y,
            seeds=(42, 43, 44),
            hgb_params={"max_depth": 6, "learning_rate": 0.08, "max_iter": 250},
        ),
    }
    if HAS_LGB:
        models["lgb"] = LogLGB(
            params={
                "n_estimators": 300,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": config.SEED,
                "verbosity": -1,
            }
        ).fit(X, y)
    return models


def _predict_blend_base_models(models: dict[str, object], X: np.ndarray) -> dict[str, np.ndarray]:
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        if name == "hgb":
            predictions[name] = np.mean(
                np.vstack([member.predict(X) for member in model]), axis=0
            )
        else:
            predictions[name] = np.asarray(model.predict(X), dtype=float)
    return predictions


def _fit_meta_predict(
    X_history: np.ndarray, y_history: np.ndarray, X_evaluation: np.ndarray
) -> dict[str, np.ndarray]:
    from scipy.optimize import nnls

    weights, _ = nnls(X_history, y_history)
    if weights.sum() <= 1e-12:
        weights = np.full(X_history.shape[1], 1.0 / X_history.shape[1])
    else:
        weights = weights / weights.sum()
    nnls_prediction = np.clip(X_evaluation @ weights, 0.01, None)

    stacker = Ridge(alpha=1.0)
    stacker.fit(X_history, y_history)
    stacker_prediction = np.clip(stacker.predict(X_evaluation), 0.01, None)
    return {"NNLS": nnls_prediction, "Stacker": stacker_prediction}


def _run_cqr(
    df: pd.DataFrame, folds: list
) -> tuple[pd.DataFrame, dict[str, object]]:
    if not folds:
        raise ValueError("CQR requires the configured temporal folds")
    calibration_fold = folds[-2] if len(folds) > 1 else folds[-1]
    holdout_fold = folds[-1]
    earlier_train = df.iloc[calibration_fold.train_idx].copy()
    calibration = df.iloc[calibration_fold.valid_idx].copy()
    validation = df.iloc[holdout_fold.valid_idx].copy()
    if calibration.empty or validation.empty:
        raise ValueError("CQR final temporal fold is empty")

    last_date = pd.to_datetime(validation[config.DATE_COL]).max()
    holdout_start = last_date.to_period("M").start_time
    calibration_dates = pd.to_datetime(calibration[config.DATE_COL])
    calibration = calibration[calibration_dates < holdout_start].copy()
    holdout_dates = pd.to_datetime(validation[config.DATE_COL])
    holdout = validation[holdout_dates >= holdout_start].copy()
    if calibration.empty:
        raise ValueError("no calibration observations precede the final holdout")
    if holdout.empty:
        raise ValueError("no final holdout observations follow the calibration period")

    X_train, X_holdout, y_train, holdout_clean, _, _ = _make_fold_features(
        earlier_train, holdout
    )
    cleaner = Cleaner().fit(earlier_train)
    calibration_clean = cleaner.transform(calibration)
    feature_builder = FeatureBuilder().fit(cleaner.transform(earlier_train))
    calibration_X_frame = _num_feats(feature_builder.transform(calibration_clean))
    holdout_X_frame = feature_builder.transform(holdout_clean)
    for column in calibration_X_frame.columns:
        if column not in holdout_X_frame.columns:
            holdout_X_frame[column] = 0.0
    X_calibration = calibration_X_frame.to_numpy(dtype=float)
    X_holdout = holdout_X_frame[calibration_X_frame.columns].fillna(0.0).to_numpy(dtype=float)

    models = _fit_catboost_quantiles(X_train, y_train)
    calibration_predictions = _predict_quantiles(models, X_calibration)
    holdout_predictions = _predict_quantiles(models, X_holdout)
    y_calibration = calibration_clean[config.TARGET_COL].astype(float).to_numpy()
    y_holdout = holdout_clean[config.TARGET_COL].astype(float).to_numpy()

    calibration_lower, _, calibration_upper, _ = enforce_monotone_quantiles(
        calibration_predictions[0.1],
        calibration_predictions[0.5],
        calibration_predictions[0.9],
    )
    before_lower, _, before_upper, _ = enforce_monotone_quantiles(
        holdout_predictions[0.1],
        holdout_predictions[0.5],
        holdout_predictions[0.9],
    )
    adjustment = cqr_adjustment(
        y_calibration,
        calibration_lower,
        calibration_upper,
        target_coverage=CQR_CALIBRATION_COVERAGE,
    )
    after_lower, after_upper = apply_cqr(before_lower, before_upper, adjustment)

    groups: list[tuple[str, np.ndarray]] = [("overall", np.ones(len(holdout), dtype=bool))]
    equipment = holdout_clean.get(
        "equipment", pd.Series(["unknown"] * len(holdout), index=holdout_clean.index)
    ).astype(str)
    for value in sorted(equipment.unique()):
        groups.append((f"equipment: {value}", (equipment == value).to_numpy()))
    distance = holdout_clean["distance"].astype(float)
    bins = pd.cut(
        distance,
        bins=DISTANCE_BUCKETS,
        labels=DISTANCE_BUCKET_LABELS,
        right=True,
        include_lowest=True,
    )
    for label in DISTANCE_BUCKET_LABELS:
        groups.append((f"distance: {label}", (bins.astype(str) == label).to_numpy()))

    records = []
    for group, mask in groups:
        if not mask.any():
            raise ValueError(f"final holdout has no observations for {group}")
        records.append(
            {
                "group": group,
                "coverage_before": float(
                    np.mean((y_holdout[mask] >= before_lower[mask]) & (y_holdout[mask] <= before_upper[mask]))
                ),
                "coverage_after": float(
                    np.mean((y_holdout[mask] >= after_lower[mask]) & (y_holdout[mask] <= after_upper[mask]))
                ),
                "target": 0.80,
                "n": int(mask.sum()),
                "adjustment": adjustment,
                "calibration_coverage": CQR_CALIBRATION_COVERAGE,
                "calibration_fold": f"{calibration_fold.name} (complete prior fold)",
                "holdout_fold": f"{holdout_fold.name} (final month)",
            }
        )
    report = pd.DataFrame(records)
    overall_coverage = float(report.loc[report["group"] == "overall", "coverage_after"].iloc[0])
    if abs(overall_coverage - 0.80) > 0.03:
        before_coverage = float(
            report.loc[report["group"] == "overall", "coverage_before"].iloc[0]
        )
        raise AssertionError(
            f"split-CQR holdout coverage {overall_coverage:.4f} is outside 0.80 +/- "
            f"0.03 (before={before_coverage:.4f}, adjustment={adjustment:.4f})"
        )
    details = {
        "calibration_fold": calibration_fold.name,
        "holdout_fold": holdout_fold.name,
        "calibration_rows": len(calibration),
        "holdout_rows": len(holdout),
        "calibration_start": str(pd.to_datetime(calibration[config.DATE_COL]).min().date()),
        "calibration_end": str(pd.to_datetime(calibration[config.DATE_COL]).max().date()),
        "holdout_start": str(holdout_start.date()),
        "holdout_end": str(pd.to_datetime(holdout[config.DATE_COL]).max().date()),
        "adjustment": adjustment,
        "calibration_coverage": CQR_CALIBRATION_COVERAGE,
        "coverage_after": overall_coverage,
    }
    return report, details


def _run_q50_blend_experiment(
    df: pd.DataFrame, folds: list, fold_predictions: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, str]:
    per_fold_predictions: dict[str, pd.DataFrame] = {}
    for fold in folds:
        train = df.iloc[fold.train_idx].copy()
        evaluation_frame = df.iloc[fold.valid_idx].copy()
        if evaluation_frame.empty:
            continue
        X_train, X_eval, y_train, eval_clean, _, _ = _make_fold_features(
            train, evaluation_frame
        )
        base_models = _fit_blend_base_models(X_train, y_train)
        base_predictions = _predict_blend_base_models(base_models, X_eval)
        q50_predictions = fold_predictions[fold.name]["q50"].to_numpy()
        base_predictions["q50"] = q50_predictions
        base_predictions["y_true"] = eval_clean[config.TARGET_COL].astype(float).to_numpy()
        base_predictions["date"] = pd.to_datetime(eval_clean[config.DATE_COL]).to_numpy()
        per_fold_predictions[fold.name] = pd.DataFrame(base_predictions)

    evaluation_records: dict[str, list[dict[str, object]]] = {
        "temporal CV": [],
        "final holdout": [],
    }
    for fold_index, fold in enumerate(folds):
        evaluation = per_fold_predictions.get(fold.name)
        if evaluation is None or fold_index == 0:
            continue
        evaluation_start = pd.to_datetime(evaluation["date"]).min()
        historical_parts = [
            per_fold_predictions[prior.name]
            for prior in folds[:fold_index]
            if prior.name in per_fold_predictions
        ]
        if not historical_parts:
            continue
        history = pd.concat(historical_parts, ignore_index=True)
        history = history[pd.to_datetime(history["date"]) < evaluation_start]
        if len(history) < 20:
            continue

        for include_q50 in (False, True):
            selected_columns = [
                column for column in ("ridge", "hgb", "lgb", "q50")
                if column in history.columns and (include_q50 or column != "q50")
            ]
            train_meta = history[selected_columns].to_numpy(dtype=float)
            eval_meta = evaluation[selected_columns].to_numpy(dtype=float)
            predictions = _fit_meta_predict(
                train_meta,
                history["y_true"].to_numpy(dtype=float),
                eval_meta,
            )
            for method, prediction in predictions.items():
                row = {
                    "fold": fold.name,
                    "method": method,
                    "q50_member": "with q50" if include_q50 else "without q50",
                    **evaluate(evaluation["y_true"].to_numpy(dtype=float), prediction),
                }
                evaluation_records["temporal CV"].append(row)
                if fold.name == folds[-1].name:
                    evaluation_records["final holdout"].append(row)

    rows = []
    for dataset, records in evaluation_records.items():
        if not records:
            raise ValueError(f"no q50 blend results for {dataset}")
        frame = pd.DataFrame(records)
        for (method, q50_member), group in frame.groupby(["method", "q50_member"]):
            rows.append(
                {
                    "evaluation": dataset,
                    "method": method,
                    "q50_member": q50_member,
                    "mae": float(group["mae"].mean()),
                    "mape": float(group["mape"].mean()),
                    "rmse": float(group["rmse"].mean()),
                    "r2": float(group["r2"].mean()),
                    "folds": ", ".join(group["fold"].astype(str)),
                }
            )
    results = pd.DataFrame(rows)

    adopt = True
    for dataset in ("temporal CV", "final holdout"):
        for method in ("NNLS", "Stacker"):
            subset = results[
                (results["evaluation"] == dataset) & (results["method"] == method)
            ].set_index("q50_member")
            if not {"without q50", "with q50"}.issubset(subset.index):
                raise ValueError(f"missing q50 blend comparison for {dataset}/{method}")
            if subset.loc["with q50", "mae"] >= subset.loc["without q50", "mae"]:
                adopt = False
    decision = "ADOPT" if adopt else "REJECT"
    return results, decision


def run_quantile_training_eval() -> Dict:
    df = load_train().copy()
    folds = temporal_folds(df, date_col=config.DATE_COL, gap_days=7)
    catboost_rows = []
    fold_predictions: dict[str, pd.DataFrame] = {}
    for fold in folds:
        tr = df.iloc[fold.train_idx].copy()
        va = df.iloc[fold.valid_idx].copy()
        if len(va) == 0:
            continue
        X_train, X_valid, y_train, valid_clean, _, _ = _make_fold_features(tr, va)
        models = _fit_catboost_quantiles(X_train, y_train)
        predictions = _predict_quantiles(models, X_valid)
        fold_predictions[fold.name] = pd.DataFrame(
            {
                "y_true": valid_clean[config.TARGET_COL].astype(float).to_numpy(),
                "q10": predictions[0.1],
                "q50": predictions[0.5],
                "q90": predictions[0.9],
                "equipment": valid_clean["equipment"].astype(str).to_numpy(),
                "distance": valid_clean["distance"].astype(float).to_numpy(),
                "date": pd.to_datetime(valid_clean[config.DATE_COL]).to_numpy(),
            }
        )
        y_valid = valid_clean[config.TARGET_COL].astype(float).to_numpy()
        for alpha in QUANTILE_LEVELS:
            alpha_predictions = predictions[alpha]
            catboost_rows.append(
                {
                    "fold": fold.name,
                    "alpha": alpha,
                    "pinball_loss": pinball_loss(y_valid, alpha_predictions, alpha),
                    "coverage": float(np.mean(y_valid <= alpha_predictions)),
                }
            )

    out_dir = config.PATHS.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    catboost_results = pd.DataFrame(catboost_rows)
    catboost_results.to_csv(
        out_dir / "e6_catboost_quantile_results.csv", index=False
    )

    oof_records = []
    for fold_name, predictions in fold_predictions.items():
        fold_rows = predictions.copy()
        fold_rows.insert(0, "fold", fold_name)
        oof_records.append(fold_rows)
    pd.concat(oof_records, ignore_index=True).to_csv(
        out_dir / "e6_quantile_oof.csv", index=False
    )

    cqr_results, cqr_details = _run_cqr(df, folds)
    cqr_results.to_csv(out_dir / "e6_cqr_coverage.csv", index=False)

    blend_results, decision = _run_q50_blend_experiment(df, folds, fold_predictions)
    blend_results.to_csv(out_dir / "e6_q50_blend_results.csv", index=False)
    decision_path = out_dir / "e6_q50_blend_decision.md"
    lines = [
        "# Q50 blend decision",
        "",
        "The final labeled holdout is F4 (September-October); temporal CV reports the "
        "mean of the fold-wise temporal evaluations. NNLS and Ridge stacker meta-models "
        "are fit only on earlier out-of-fold predictions dated before each evaluation fold.",
        "",
        f"CQR calibration: {cqr_details['calibration_fold']} "
        f"({cqr_details['calibration_start']} through {cqr_details['calibration_end']}); "
        f"final holdout: {cqr_details['holdout_fold']} "
        f"({cqr_details['holdout_start']} through {cqr_details['holdout_end']}).",
        "",
        f"Pipeline setting: Q50 blend is {decision}; "
        f"config.USE_Q50_BLEND={decision == 'ADOPT'}.",
        "",
        "| Evaluation | Method | Q50 member | MAE | MAPE | RMSE | R2 | Folds |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for _, row in blend_results.iterrows():
        lines.append(
            f"| {row['evaluation']} | {row['method']} | {row['q50_member']} | "
            f"{row['mae']:.4f} | {row['mape']:.4f} | {row['rmse']:.4f} | "
            f"{row['r2']:.6f} | {row['folds']} |"
        )
    lines.extend(
        [
            "",
            f"Decision: **{decision}** q50 in the NNLS and stacker blend only when "
            "MAE improves for both methods on both temporal CV and the final holdout.",
        ]
    )
    decision_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "catboost_rows": len(catboost_results),
        "cqr_rows": len(cqr_results),
        "q50_decision": decision,
        "cqr_details": cqr_details,
    }


def train_and_write_diagnostics():
    """Train quantile LGB on full train, predict on validation, write diagnostics CSV with p10,p50,p90."""
    df = load_train().copy()
    val = load_validation().copy()
    cleaner = Cleaner().fit(df)
    dfc = cleaner.transform(df)
    valc = cleaner.transform(val)
    fb = FeatureBuilder().fit(dfc)
    Xtr = _num_feats(fb.transform(dfc)).values
    Xva = _num_feats(fb.transform(valc)).values
    ytr = dfc[config.TARGET_COL].astype(float).values
    try:
        import lightgbm as lgb
        models = {}
        for alpha, name in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]:
            m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbosity=-1)
            m.fit(Xtr, ytr)
            models[name] = m
        p10 = np.clip(models["q10"].predict(Xva), 0.01, None)
        p50 = np.clip(models["q50"].predict(Xva), 0.01, None)
        p90 = np.clip(models["q90"].predict(Xva), 0.01, None)
        p10, p50, p90, cr = enforce_monotone_quantiles(p10, p50, p90)
        diag = pd.DataFrame({
            "load_id": val["load_id"].astype(str).values,
            "p10": np.round(p10, 2),
            "p50": np.round(p50, 2),
            "p90": np.round(p90, 2),
        })
        outp = config.PATHS.outputs_dir / "validation_predictions_diagnostics.csv"
        outp.parent.mkdir(parents=True, exist_ok=True)
        diag.to_csv(outp, index=False)
        # save quantile models
        art_dir = config.PATHS.root / "artifacts"
        art_dir.mkdir(exist_ok=True)
        joblib.dump({"models": models, "cleaner": cleaner, "fb": fb}, art_dir / "quantile_models.joblib")
        return {"crossing_rate_trainval": cr, "diag_path": str(outp)}
    except Exception as e:
        return {"error": str(e)[:200]}


if __name__ == "__main__":
    print(run_quantile_training_eval())
