# Final Report (summary)

## 1) Problem and data overview
- Train: `data/raw/train_test.csv`, 48,000 rows, 2025-01-01..2025-10-31 (has `posted_rate`).
- Validation: `data/raw/validation.csv`, 12,000 rows, 2025-11-01..2025-12-31 (predict `predicted_rate`).
- December chart inputs: `data/raw/december_chart_inputs.csv` (31 rows, fixed lane Lexington→Fort Wayne).

## 2) Validation and split approach (required)
- Primary: forward-chaining temporal CV (no random K-Fold). Folds defined in `reports/split_design.md` (e.g. train <= Apr -> validate May, etc.), with emphasis on most recent folds.
- Cold-start risk: 8 unseen cities appear in validation (~12% of rows touch them) => geometry-first features and safe fallbacks are required.
- Leakage controls: `Cleaner`/`FeatureBuilder` fit on training folds only; same-date aggregates used only when label-free/available at prediction time (documented in code/comments).
- Model selection uses temporal CV metrics (MAE/RMSE/MAPE/R2). See `reports/model_comparison.md` and `reports/baseline_results.md`.

## 3) Data-quality issues and fixes
- Negative weights -> set absolute value + `weight_was_negative` flag; impute missing weights using equipment-wise median learned on train.
- Missing `market_index` -> imputed from same-date median (fallback global median) + flag.
- Distance anomalies flagged via haversine ratio; `distance_raw` retained.
- Target is heavy-tailed; models trained on `log1p(rate)`.
- Unseen cities handled via geometry features and fallbacks (design goal).

## 4) Features and model
- Features (minimal baseline set): log distance, distance, distance^2, haversine ratio (if available), log weight, weight pct cap, market/quote signals, equipment dummies, basic calendar (dow/weekend). See `src/freight_rate/features.py`.
- Models evaluated: baselines (RPM medians, Ridge on log), `LogRidge`, `LogHGB` (sklearn HistGradientBoosting on log target). See `reports/model_comparison.md`.
- Final pipeline: fit on all train, predict validation -> `outputs/validation_predictions.csv` (template order). December predictions written to `outputs/december_chart_inputs_completed.csv` and scored via `score.py`.

## 5) December prediction chart
- Generated via `python score.py ...` -> `outputs/scorer_results/candidate_december.png` (produced by provided scorer). Interpretation: curve reflects model + available regime inputs; with limited December history in training, treat as extrapolative and state limitations.

## 6) Limitations and next steps
- Only ~10 months of train history; December seasonality/holidays not directly learned.
- Current model is a strong baseline (sklearn HGB on log) but not yet full LightGBM/CatBoost + Optuna + blending stack from the full playbook.
- Need deeper EDA evidence artifacts, cold-city evaluation, SHAP/error analysis, and automated PDF/DOCX report export.
- Next steps: add full GBM tuning, blending, conformal intervals (optional), and strengthen cold-start features.

## Artifacts
- `reports/baseline_results.md`, `reports/model_comparison.md`, `reports/split_design.md`, `outputs/validation_predictions.csv`, `outputs/december_chart_inputs_completed.csv`, `outputs/scorer_results/candidate_december.png`.
