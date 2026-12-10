# EDA Findings (expanded)

## Figures (saved)
- `reports/figures/eda_train_rows_by_month.png`
- `reports/figures/eda_rpm_by_equipment.png`
- `reports/figures/eda_distance_ratio_hist.png`
- `reports/figures/eda_posted_rate_hist.png`
- OOF error plots: `reports/figures/oof_residuals_vs_pred.png`, `oof_abs_error_by_equipment.png`, `oof_abs_error_by_fold.png`

## Key observations (from quick analysis)
- Train covers 2025-01-01..2025-10-31 (48k rows). Validation covers 2025-11-01..2025-12-31 (12k rows). No random split should be used.
- Negative weights exist in raw data (seen in prior checks) -> fixed by `abs(weight)` + flag in `Cleaner`.
- Missing weights/market_index handled via train-learned medians / same-date medians + flags.
- Distance vs haversine shows some ratio outliers; `is_distance_anomaly` flag is computed (ratios outside [1.05,1.4] highlighted in plot).
- Target `posted_rate` is heavy-tailed; modeling uses `log1p(posted_rate)`.
- 8 cities unseen in validation: requires geometry-first features and fallbacks (lane->region->global) in design.

## Decisions (implemented)
- Cleaning: `src/freight_rate/cleaning.py` (fit on train, transform inference) with weight/market_index/distance anomaly handling.
- Features: `src/freight_rate/features.py` baseline geometry+equipment+market+calendar features.
- Validation: temporal forward-chaining folds in `src/freight_rate/validation.py`, OOFs saved to `outputs/oof_predictions.csv`.
- Modeling: sklearn HGB ensemble + Ridge blended with OOF-chosen weights + bias correction (see `reports/model_comparison.md`).

## Where implemented
- `src/freight_rate/cleaning.py`, `src/freight_rate/features.py`, `src/freight_rate/validation.py`, `src/freight_rate/cv_train.py`, `src/freight_rate/plot_error_analysis.py`, `src/freight_rate/eda_make_figures.py`.
