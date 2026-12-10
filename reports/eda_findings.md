# EDA Findings (full)

## Data scope
- **Train:** `data/raw/train.csv` — 48,000 rows, 2025-01-01 through 2025-10-31 (10 months).
- **Validation:** `data/raw/validation.csv` — 12,000 rows, 2025-11-01 through 2025-12-31 (2 months). No random split; time-based CV only.
- **Raw fields (common):** `load_id`, `pickup`, `delivery`, `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `distance`, `equipment`, `weight`, `date`, `market_index`, `quote_signal`, `posted_rate` (train only).

## Figures (saved under `reports/figures/`)
- `eda_train_rows_by_month.png` — row counts per month (train).
- `eda_rows_by_month_train_val.png` — train vs validation row counts by month.
- `eda_equipment_counts.png` — equipment distribution (train).
- `eda_posted_rate_hist.png` — `posted_rate` distribution (train).
- `eda_rpm_by_equipment.png` — rate-per-mile by equipment (train, outliers hidden in boxplot view).
- `eda_distance_ratio_hist.png` — `distance / haversine(pickup,delivery)` histogram with reference lines (train).
- OOF diagnostics: `oof_residuals_vs_pred.png`, `oof_abs_error_by_equipment.png`, `oof_abs_error_by_fold.png`.

## Key observations
1. **Temporal split is mandatory.** Training ends Oct 2025; validation is Nov–Dec 2025. Any random shuffle would leak future information.
2. **Negative weights appear in raw data (historical).** Handled in `src/freight_rate/cleaning.py`: take `abs(weight)` and set `weight_was_negative` flag; median imputation uses train-fit medians.
3. **Missing values.** `weight`, `market_index` may be missing; imputed with train-learned statistics and flagged (`weight_missing`, `market_index_missing`). Same-date median fallback patterns are used where applicable in feature engineering logic.
4. **Distance sanity.** Haversine vs provided `distance` can be anomalous; ratio plot highlights outliers; `is_distance_anomaly` flag is computed in cleaning/features pipeline.
5. **Target skew.** `posted_rate` is heavy-tailed; models train on `log1p(posted_rate)` and invert at prediction time.
6. **Cold/partial geography risk.** Some validation pickup/delivery locations may be unseen in train (documented in prior analyses). Geometry-first features and fallbacks (lane → region/group → global aggregates) are the mitigation strategy in design.
7. **Equipment mix.** Distribution varies by equipment type; RPM differs materially by equipment (see boxplot) — equipment should remain a first-class feature.

## Cleaning decisions (`src/freight_rate/cleaning.py`)
- Fit transforms on training only; persist medians/flags behavior via saved artifacts (`artifacts/model_artifacts.joblib`).
- `weight = abs(weight)` when negative; record flags.
- Impute `weight`, `market_index` with train medians; add missing flags.
- Compute distance anomaly flag from `distance` vs haversine ratio thresholds.

## Feature decisions (`src/freight_rate/features.py`)
- Geometry: haversine distance, log distance, simple distance transforms, ratio features as implemented.
- Categorical: equipment indicators / encoding consistent with training pipeline.
- Market/calendar: `market_index`, `quote_signal`, date parts (dow/month etc., as in code).
- All feature assembly is reproducible via `FeatureBuilder` fitted on train.

## Validation & modeling (summary)
- Temporal forward-chaining folds via `src/freight_rate/validation.py`; OOF predictions saved to `outputs/oof_predictions.csv`.
- Current production blend (see `reports/model_comparison.md`, `artifacts/model_artifacts.joblib`): Ridge + HGB ensemble with OOF-selected weights and bias correction (LightGBM may be included depending on run).
- Error analysis and plots: `reports/error_analysis.md`, `reports/figures/oof_*.png`.

## Repro commands
```bash
python -m freight_rate.eda_make_figures
python -m freight_rate.cv_train
python -m freight_rate.plot_error_analysis
python -m freight_rate.error_analysis
```

## References
- `src/freight_rate/eda.py`, `src/freight_rate/eda_make_figures.py`
- `reports/model_comparison.md`, `reports/error_analysis.md`
- `reports/figures/` 
