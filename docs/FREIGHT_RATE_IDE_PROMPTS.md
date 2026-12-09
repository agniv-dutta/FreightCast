# Freight Rate Prediction: IDE Prompt Playbook

Execute the prompts **in order** in Cursor / Claude Code / Copilot Chat / Windsurf. Each prompt is self-contained, has an explicit **Definition of Done (DoD)**, and builds on the previous one. Do not skip the gates: they are what separates a leaderboard-chasing notebook from a defensible, reproducible solution.

---

## 0. Project identity

**Name candidates** (pick one; kebab-case for the repo):

| Name | Vibe |
|---|---|
| `lanerate` | Short, memorable: rate per lane |
| `freightcast` | Forecasting angle (December chart) |
| `haul-rate-forecaster` | Descriptive, recruiter-friendly |
| `ratelens` | Analytical / explainability angle |
| `spotter-freight-rate-ml` | Matches the assessment context directly |
| `loadquote-ml` | Quote-engine angle |

**GitHub description (≤350 chars, 282 used):**
> Reproducible freight rate prediction pipeline: leakage-safe temporal validation, geo and market-regime features, cold-start city handling, robust cleaning, LightGBM/CatBoost ensemble on log-rate, validated submission CSV and fixed December forecast chart.

**Topics:** `machine-learning` `freight` `logistics` `lightgbm` `catboost` `time-series-validation` `feature-engineering` `tabular-data` `mlops`

---

## 1. What the data actually says (verified facts: bake these into your decisions)

| # | Finding | Consequence |
|---|---|---|
| 1 | Train = 48,000 loads, **2025-01-01 → 2025-10-31**, no missing days. Validation = 12,000 loads, **2025-11-01 → 2025-12-31** | The real task is **forecasting forward in time**. Random K-Fold would be optimistic and wrong. Use forward-chaining temporal CV. |
| 2 | Validation contains **8 cities never seen in train** (Jackson, Norfolk, Knoxville, Chicago, Allentown, Laredo, Charlotte, San Diego). **~12% of validation rows touch one**; 736 of 4,214 validation lanes are unseen | City-name target encoding / one-hot will fail on those rows. Model must generalize through **geometry (lat/lon, distance, bearing, region)**, with city-level stats only as a shrunk, optional feature. Validate with a **grouped-by-city** holdout. |
| 3 | `weight`: **292 negative values** in train (145 in validation), 300 NaN (165 in validation); `abs()` range is 5,000–47,500 with a hard cap at 47,500 | Sign-flip errors: take `abs`. Impute NaN with equipment-wise median plus a missing flag. Treat 47,500 as a clipped/censored boundary. |
| 4 | `market_index`: 374 NaN (0.8%) in train, 249 in validation. Per-day mean is smooth (lag-1 autocorr ≈ 0.93) with per-load noise (σ ≈ 0.025) | It's a **daily regime signal + noise**. Build `market_index_daily_median` from same-date rows, impute NaN from it, and add short rolling/lag features. |
| 5 | `quote_signal` has no missing values; weak linear correlation with rate-per-mile (~0.07–0.11) but non-zero | Probably nonlinear/interactive. Let GBM test it; ablate to confirm. |
| 6 | `distance` ≈ **1.19 × great-circle** (corr 0.9995), but **~499 train rows (1.0%) and 142 validation rows have distance > 1.4× great-circle**; nearly all of these also have extreme rate-per-mile | Either corrupted distance or detour loads, and the label appears to move with them. **Investigate empirically (see Prompt 3)**: don't blindly drop or overwrite. |
| 7 | Target `posted_rate`: median ≈ $2,031, **max $25,533**, heavy right tail; rate/mile has 0.1% tail > 10 $/mi vs 99th pct 3.18 | Model **log(rate)** (relative error), use robust loss, compare drop vs downweight vs keep. |
| 8 | Spearman(rate, distance) = **0.976**. Rate/mile by equipment: Reefer > Flatbed > Dry Van | Distance dominates. The remaining gain is in **rate-per-mile structure**: equipment × distance curve, market regime, weight, lane effects. |
| 9 | Monthly mean rate/mile in train rises Jan→Jun (2.10→2.33), then softens. `market_index` tracks this regime | Only 10 months of history, **no December in train**. Don't use `month`/`dayofyear` as free features (can't extrapolate). Let `market_index` carry seasonality. |
| 10 | **December chart inputs contain only** `pickup, delivery, distance, equipment, weight, date`: no lat/lon, no `market_index`, no `quote_signal` | Lat/lon come from a city lookup built from train; **daily `market_index`/`quote_signal` for December dates come from `validation.csv`** (it covers through 2025-12-31). Same feature pipeline, same code path. |
| 11 | Lexington→Fort Wayne exists in train (32 rows, mean distance 364 mi) | Good in-distribution check for the December chart. |
| 12 | Files are uploaded as `train-test.csv` etc. (hyphens); the assessment expects `data/train_test.csv` (underscores) | Normalize names in `config.py`; document in README. |

**Scorer contract (`score.py`):** predictions CSV = exactly `load_id,predicted_rate`, 12,000 unique IDs `TE-000001…TE-012000`, all > 0 and finite. December CSV = original 7 columns in original order, 31 daily rows 2025-12-01…2025-12-31, fixed lane/distance/equipment/weight, all predictions > 0. Final metrics are computed by Spotter (**metric undisclosed**, so optimize for robustness across MAE, RMSE, MAPE and R²).

---

## 2. Target architecture

```
freight-rate-ml/
├── data/
│   ├── raw/                      # git-ignored (or tiny samples committed)
│   └── processed/
├── src/freight_rate/
│   ├── config.py                 # paths, seeds, constants, column names
│   ├── io.py                     # loaders + schema validation
│   ├── cleaning.py               # deterministic, fit-on-train cleaning
│   ├── features.py               # sklearn-compatible feature builder
│   ├── validation.py             # temporal CV, cold-city CV, metrics
│   ├── models.py                 # baseline, LGBM, CatBoost, residual model
│   ├── ensemble.py               # blending + bias correction
│   ├── train.py                  # train/CV/final fit CLI
│   ├── predict.py                # validation + December inference
│   └── report.py                 # figures + PDF/DOCX report
├── tests/
├── notebooks/01_eda.ipynb
├── reports/ (figures, eda_findings.md, model_card.md, final_report.pdf)
├── outputs/ (validation_predictions.csv, december_completed.csv, scorer_results/)
├── score.py                      # provided; do not modify
├── requirements.txt  pyproject.toml  Makefile  README.md  .gitignore
```

**Modeling strategy (the "best-accuracy" bet):**
1. Parametric backbone: `log(rate) ~ log(distance) + equipment` (captures the dominant, smooth structure and extrapolates safely).
2. Gradient-boosted residual/direct models on **log(rate)** (LightGBM + CatBoost, different seeds/feature views).
3. Blend with weights fit on **out-of-time** folds, apply a smearing/bias correction for dollar-scale accuracy.
4. Cold-start safe: geometry first, shrunk city/lane statistics second.

---

## 3. The prompts

### PROMPT 0: Global rules (paste into `.cursorrules` / `CLAUDE.md` / custom instructions first)

```text
You are a senior ML engineer (15+ years) building a production-quality tabular regression
solution for a freight-rate prediction assessment. Follow these rules in every task:

PROJECT FACTS
- Labeled data: data/raw/train_test.csv (48,000 rows; 2025-01-01..2025-10-31; target posted_rate).
- Unlabeled data to predict: data/raw/validation.csv (12,000 rows; 2025-11-01..2025-12-31; IDs TE-000001..TE-012000).
- Columns: load_id,pickup,delivery,pickup_lat,pickup_lon,delivery_lat,delivery_lon,distance,
  equipment(Dry Van|Reefer|Flatbed),weight,date,market_index,quote_signal,posted_rate(train only).
- Validation is FUTURE data and contains 8 cities not present in train.
- The provided score.py must not be modified. Its contract: predictions CSV has exactly
  columns load_id,predicted_rate; 12,000 unique ids; all values finite and > 0.
  December file keeps its original 7 columns/order, 31 daily rows, all predictions > 0.

ENGINEERING RULES
- Python 3.10+, type hints, docstrings, small pure functions, no notebooks-only logic:
  anything used for the final result lives in src/freight_rate/ and is runnable via CLI.
- Determinism: a single SEED in config.py; set seeds for numpy, lightgbm, catboost.
- NO LEAKAGE: never fit imputers/encoders/statistics on validation or on future folds.
  Features may use same-date, label-free aggregates (e.g., daily median market_index)
  because they are available at prediction time; document this explicitly.
- Validation must be forward-in-time (train earlier, validate later). Never random K-Fold.
- Never modify raw data in place. Cleaning is a deterministic, logged transformation.
- Every claim in the report must be backed by a saved artifact (metric table, figure).
- Log row counts before/after each cleaning step. Fail loudly on schema violations.
- Write pytest tests for cleaning, features, schema checks, and submission format.
- Keep dependencies minimal and pinned with compatible ranges in requirements.txt.
- Prefer clarity over cleverness. Comment the WHY, not the WHAT.

Acknowledge these rules, then wait for the first task.
```

---

### PROMPT 1: Scaffold the repository

```text
Create the repository scaffold for "freight-rate-ml" exactly as follows:

freight-rate-ml/
  data/raw/.gitkeep, data/processed/.gitkeep
  src/freight_rate/{__init__,config,io,cleaning,features,validation,models,ensemble,train,predict,december,report}.py
  tests/ (empty __init__ + conftest.py with tiny synthetic fixtures)
  notebooks/, reports/figures/, outputs/
  score.py (copy of the provided file, untouched)
  requirements.txt, pyproject.toml, Makefile, README.md, .gitignore

Details:
- requirements.txt: matplotlib>=3.8,<4; numpy>=1.26,<3; pandas>=2.0,<3 (scorer deps) PLUS
  scikit-learn>=1.4, lightgbm>=4.3, catboost>=1.2, scipy>=1.11, optuna>=3.5, shap>=0.45,
  joblib, pyarrow, pytest, ruff, python-docx or reportlab (report generation).
- config.py: SEED=42; Path constants (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR); file-name constants that
  accept both train_test.csv and train-test.csv (hyphen/underscore) by resolving whichever exists;
  column-name lists (CAT_COLS, NUM_COLS, TARGET="posted_rate", ID="load_id");
  FIXED December constants copied from score.py.
- Makefile targets: setup, test, lint, eda, train, predict, december, score, report, all.
- .gitignore: data/raw/*.csv, data/processed/, *.pkl, __pycache__, .venv, outputs/scorer_results is KEPT.
- README.md skeleton with sections: Overview, Setup, Data placement, Run (make all), Repo layout,
  Validation strategy, Results, Reproducibility, Limitations.

DoD: `make setup && make test` runs (tests may be trivial) and `python -c "import freight_rate"` works.
```

---

### PROMPT 2: Data loading and contract tests

```text
Implement src/freight_rate/io.py and tests/test_io.py.

1. load_train(), load_validation(), load_template(), load_december_inputs():
   - parse `date` as datetime64, enforce dtypes (category-like strings stay str).
   - verify expected columns exist (train has posted_rate; validation does not).
2. validate_schema(df, kind): raise ValueError with clear messages for missing columns,
   duplicate load_id, unknown equipment values, non-finite lat/lon/distance.
3. Contract tests (pytest) on the real files if present, else skip:
   - train: 48,000 rows, unique ids, date range 2025-01-01..2025-10-31.
   - validation: 12,000 rows, ids exactly TE-000001..TE-012000, date range 2025-11-01..2025-12-31.
   - template ids == validation ids (same set, same order).
   - December file: 31 rows, original 7 columns/order.
4. Provide a `data_report(df)` function returning a dict of row count, null counts per column, dtypes.

DoD: tests pass; running `python -m freight_rate.io` prints a compact data report for all four files.
```

---

### PROMPT 3: EDA and data-quality audit (the highest-leverage step; do it properly)

```text
Create notebooks/01_eda.ipynb (thin: calls functions) AND reports/eda_findings.md (human summary).
Put reusable plotting/analysis helpers in src/freight_rate/eda.py. Save figures to reports/figures/.

Answer each question with a number, a figure, and a decision:

A. Temporal structure
 1. Rows per day/week, rate-per-mile (rate/distance) by week and by equipment. Confirm train covers
    Jan-Oct and validation Nov-Dec; show validation feature drift vs train (KS test + overlay
    histograms for distance, weight, market_index, quote_signal, equipment mix, lane mix).
 2. Daily market_index and quote_signal series (train+validation): autocorrelation, smoothness,
    relationship to daily mean rate-per-mile (lagged and same-day correlation).

B. Target
 3. Distribution of posted_rate and log(posted_rate); rate-per-mile vs distance (log-log) by equipment.
 4. Quantify target outliers using a ROBUST residual from a simple baseline
    (log rate ~ log distance + equipment), flag |robust z| > 5. Report count, share, and whether they
    concentrate on equipment, lane, date, distance bucket, or rows with corrupted distance/weight.

C. Distance / geometry
 5. Compute haversine; ratio = distance / haversine. Show distribution; list rows with ratio >1.4 or <1.05
    (train: ~499 above 1.4; validation: ~142). Test whether rate follows the REPORTED distance or the
    geometric distance for these rows (regress log rate on each; compare residuals on the flagged subset).
    DECISION REQUIRED: keep as-is / replace with lane-median distance / replace with 1.19*haversine /
    add an is_distance_anomaly flag. Justify with evidence.
 6. Per-lane distance variability (pickup,delivery): the same lane has different distances across loads
    (std ~19 mi). Characterize it (noise vs real routing).
 7. City coordinates are one-to-one with city names in train; verify the same holds in validation for
    the 8 unseen cities. Note coordinates look synthetic (not real-world): do NOT use external geodata.

D. Weight
 8. Negative weights (292 train / 145 validation): confirm abs(weight) matches the positive distribution.
    Missing weight (300/165): check missingness vs equipment/date/target (MAR vs MNAR).
    Inspect the cap at 47,500 (count at/near cap) and weight-vs-rate-per-mile effect by equipment.

E. Missing market_index
 9. 374 train / 249 validation NaN: is it random? Can it be recovered from same-date rows?

F. Cold-start
 10. List the 8 unseen cities, the share of validation rows and lanes touching them, and their
     geographic position relative to seen cities (nearest seen neighbor distances).

G. Duplicates and integrity
 11. Duplicate rows, duplicate (date,pickup,delivery,equipment,weight) combos, pickup==delivery, impossible values.

Output reports/eda_findings.md with a table: Issue | Evidence | Decision | Where implemented.

DoD: every issue has a decision; figures saved; no model training yet.
```

---

### PROMPT 4: Cleaning module (deterministic, fit-on-train)

```text
Implement src/freight_rate/cleaning.py using the decisions in reports/eda_findings.md.

Design as a scikit-learn-style class `Cleaner` with fit(train_df) and transform(df) so that any
statistic (e.g., equipment-wise weight medians, lane-median distance) is learned on TRAIN ONLY.

Steps (adapt to EDA evidence):
1. weight_was_negative = weight < 0; weight = abs(weight).
2. weight_missing flag; impute with equipment-wise median learned in fit().
3. weight_at_cap flag (== 47,500 after abs).
4. market_index_missing flag; impute using the SAME-DATE median of market_index computed from the rows being
   transformed (label-free), falling back to the nearest previous date if the day is empty.
5. Distance: apply the decision from EDA (flag + optional replacement). Always keep `distance_raw`.
6. Add `is_distance_anomaly` = distance / haversine outside [1.05, 1.4] (thresholds from EDA).
7. Return a cleaning log DataFrame: step, rows_affected, share, action. Persist to reports/cleaning_log.csv.

Target handling (training only, separate function `select_training_rows`):
 - Support three modes: "keep", "drop_outliers", "downweight_outliers" (sample_weight=0.3 for robust-z>5).
 - Never drop or alter ANY row of validation.csv or December inputs.

Tests: negative weight becomes positive; NaN weight imputed with train median not validation median;
transform on validation does not change row count or order; cleaning is idempotent.

DoD: tests pass; cleaning_log.csv produced; row counts preserved for inference data.
```

---

### PROMPT 5: Feature engineering

```text
Implement src/freight_rate/features.py with a `FeatureBuilder` (fit/transform, train-only statistics).
Must work for train, validation and the December chart rows through the SAME code path.

Core features
- log_distance, distance, distance^2 (scaled), haversine, distance/haversine ratio (circuity).
- equipment (categorical) and interactions: equipment x log_distance (GBMs can learn it, but give the
  linear backbone explicit terms).
- weight, log_weight, weight_pct_of_cap (weight/47500), weight_bucket; weight x equipment.
- Geometry: bearing, delta_lat, delta_lon, midpoint lat/lon, pickup/delivery lat/lon,
  east_west and north_south component distances, is_cross_country (|delta_lon| large).
- Region features derived from coordinates (coarse grid or KMeans(k~8) fit on all unique city
  coordinates from train+validation+December; coordinates are label-free so this is allowed),
  pickup_region, delivery_region, region_pair.
- Market regime: market_index (cleaned), market_index_daily_median, rolling 3/7/14-day means of the daily
  median (use ONLY dates <= current date), 1/3/7-day lagged values, delta vs 7-day mean,
  quote_signal, quote_signal_daily_median, quote_signal_rolling_7d, quote_signal - daily median.
  Daily medians are computed within whichever dataset is being transformed PLUS prior history; for the
  December chart, take them from validation.csv daily aggregates for the matching date.
- Calendar (use cautiously, 10 months only): day_of_week, is_weekend, week_of_month, days_to_month_end.
  Do NOT include month or day_of_year as features in the primary model (cannot extrapolate to December).
- Lane statistics (SHRUNK, train-only, smoothed target encoding with K-fold-out-of-fold fitting during CV):
  lane_log_rpm_mean (pickup,delivery), pickup_city_log_rpm_mean, delivery_city_log_rpm_mean, lane_count.
  Backoff chain for unseen entities: lane -> pickup-region x delivery-region -> global equipment mean.
  Provide a boolean `lane_seen` and `pickup_seen/delivery_seen` so the model knows when stats are fallbacks.
  Provide a flag `use_city_stats` so the model can be trained fully WITHOUT city identity (cold-start variant).

Feature sets
 - FS_GEO: no city-identity features at all (cold-start safe).
 - FS_FULL: GEO + shrunk lane/city stats.

Tests: no NaN/inf in output; same columns for train/validation/December; rolling features never use future
dates (assert with a synthetic frame); unseen cities receive fallback stats; deterministic output.

DoD: `FeatureBuilder().fit(train).transform(validation)` returns a numeric frame with identical columns to
train features; feature list documented in reports/feature_catalog.md.
```

---

### PROMPT 6: Validation framework (decide the split; it will go in the report)

```text
Implement src/freight_rate/validation.py.

Split design (document the reasoning; the assessment requires it in the report):
 1. PRIMARY: forward-chaining (expanding window) temporal CV on train_test.csv.
    Folds (by date, with a 7-day gap between train end and validation start to mimic forecasting lag):
      F1: train Jan-Apr    -> validate May
      F2: train Jan-May    -> validate Jun-Jul
      F3: train Jan-Jul    -> validate Aug-Sep
      F4: train Jan-Aug    -> validate Sep-Oct (most recent; weight this fold in model selection)
    Also a FINAL HOLDOUT: train Jan-Aug, validate Sep-Oct, used ONLY for confirming the final recipe.
 2. COLD-START: GroupKFold by city (hold out 6-8 cities entirely, both as pickup and delivery; drop or
    mark rows touching them) to mimic the 8 unseen validation cities. Report metrics separately for
    rows touching held-out cities.
 3. Stability: report metrics by equipment, distance bucket (<300, 300-800, 800-1500, 1500-2500, 2500+),
    month, weight bucket, is_distance_anomaly, lane_seen vs unseen.

Metrics (Spotter's metric is unknown, so report all):
  MAE ($), RMSE ($), MAPE (%), sMAPE (%), median APE, R2, RMSLE, bias (mean error %), P90 APE.

Utilities: `temporal_folds(df)`, `city_group_folds(df)`, `evaluate(y_true, y_pred) -> dict`,
`segment_report(df, y_true, y_pred, by=...)`, `cv_run(model_factory, feature_set, fold_iter) -> OOF frame`.
OOF predictions must be saved (outputs/oof_*.parquet) for later blending.

CRITICAL: refit Cleaner/FeatureBuilder INSIDE each fold using only the fold's training rows.

Tests: no fold's validation date <= its train date max + gap; city folds have disjoint held-out cities.

DoD: a table of fold dates and sizes is printed and saved to reports/split_design.md with a short rationale.
```

---

### PROMPT 7: Baselines (set the bar before anything fancy)

```text
In src/freight_rate/models.py implement and cross-validate (using Prompt 6 folds) these baselines:

 B0: global rate-per-mile median x distance.
 B1: per-equipment rate-per-mile median x distance.
 B2: Ridge on [log_distance, equipment dummies, equipment x log_distance, log_weight, market_index,
     quote_signal] predicting log(rate); back-transform with smearing correction.
 B3: B2 + geometry/region features.
 B4: LightGBM default on FS_GEO predicting log(rate).

Produce reports/baseline_results.md: metric table per fold and averaged, plus segment table for B4.
State what each increment buys (e.g., how much market_index adds to MAPE).

DoD: a clear leaderboard of baselines, all out-of-time. B2 is the "linear backbone" for later use.
```

---

### PROMPT 8: Primary models and tuning

```text
Implement in src/freight_rate/models.py:

 M1 `ResidualGBM`: fit the linear backbone (B2/B3) on train, then LightGBM on the residual of log(rate).
    Final log prediction = backbone + gbm_residual. (Extrapolates smoothly in distance; GBM captures
    interactions.)
 M2 `DirectLGBM`: LightGBM on log(rate) (and a variant on log(rate/distance); compare).
 M3 `DirectCatBoost`: CatBoost on log(rate) with cat_features = equipment, pickup_region, delivery_region.
 M4 `DirectLGBM_GEO` on FS_GEO only (cold-start-safe), and `FULL` with shrunk city stats.

Loss: compare L2, Huber (alpha tuned), and L1 in log space; compare sample_weight policies from Prompt 4.
Add monotonic constraints where defensible (e.g., +log_distance, +market_index) and test their effect on
temporal CV; keep only if non-negative.

Tuning with Optuna (TPE, 60-100 trials, pruner enabled) optimizing the MEAN of the temporal folds with
extra weight on F4. Search: num_leaves 15-127, learning_rate 0.01-0.1, min_child_samples 20-300,
feature_fraction 0.5-1.0, bagging_fraction 0.5-1.0, lambda_l1/l2, max_bin; catboost depth 4-10, l2_leaf_reg,
learning_rate. Use early stopping INSIDE each fold using the last 10% of that fold's training dates
(not random rows). Save best params to reports/best_params.json and study history to reports/optuna_*.csv.

Report: for every model, metrics on (a) temporal CV, (b) final holdout, (c) cold-city CV.
Select candidates based on (b) and (c) jointly, not on in-sample or a single fold.

DoD: reports/model_comparison.md with a leaderboard and a 1-paragraph justification of the shortlist.
```

---

### PROMPT 9: Ensemble and calibration

```text
Implement src/freight_rate/ensemble.py.

1. Blend shortlisted models in LOG space with non-negative weights summing to 1, fit on the OUT-OF-TIME OOF
   predictions (scipy.optimize / NNLS on log-error, then check dollar-scale metrics). Compare against the
   best single model and a simple average. Keep the blend only if it improves the most recent fold AND the
   cold-city CV.
2. Dollar-scale bias correction: log-space models give median-ish predictions; evaluate Duan smearing factor
   exp(mean residual) learned on OOF, and an equipment-wise variant. Choose the variant that minimizes the
   blended objective: 0.4*MAPE + 0.3*(MAE/mean rate) + 0.3*(RMSE/mean rate) on the latest fold.
3. Guardrails: clip predictions to [0.5 x, 2.0 x] of the lane/equipment rate-per-mile baseline? Test whether this helps
   OOF; adopt only if it does and document it. Always enforce predicted_rate > 0 and finite.
4. Drift sanity: compare the distribution of predicted rate-per-mile on validation vs the last 2 months of
   train; flag shifts > 10% in median and investigate (market_index regime in Nov-Dec).

DoD: reports/ensemble.md with weights, OOF metrics (single vs blend, raw vs bias-corrected) and the final
recipe. No use of validation.csv labels (there are none).
```

---

### PROMPT 10: Error analysis and robustness

```text
Create src/freight_rate/analysis.py and reports/error_analysis.md.

 - Worst 100 OOF errors: what do they have in common (distance anomaly, weight cap, equipment, new market regime)?
 - Residual vs: distance, weight, market_index, quote_signal, date, equipment, lane_seen. Plot with LOWESS.
 - Calibration plot (pred vs actual deciles), and error by predicted-rate bucket (heteroscedasticity check).
 - SHAP summary + dependence plots for the best GBM (top 10 features). Check that effects are monotone/sane:
   rate must rise with distance; reefer premium over dry van; market_index positive effect.
 - Perturbation tests: +-10% weight, +-0.05 market_index, swap equipment; confirm prediction responses are
   plausible and not wild.
 - Cold-start check: simulate unseen cities and compare error for lane_seen vs unseen.
 - Identify any systematic bias in the most recent month and decide whether recency weighting
   (exponential decay by date) improves F4; test half-lives of 30/60/90 days.

Convert findings into at most 3 concrete improvements, implement the ones with measurable OOF gains,
re-run Prompts 8-9 evaluation, and record before/after.

DoD: every retained change has a before/after metric row; no change is kept on intuition alone.
```

---

### PROMPT 11: Final training and validation predictions

```text
Implement src/freight_rate/train.py and src/freight_rate/predict.py with a CLI:

  python -m freight_rate.train --config final     # fits cleaner, features, models on ALL train_test.csv
  python -m freight_rate.predict --split validation  # writes outputs/validation_predictions.csv

Requirements
 - Final fit uses ALL labeled rows with the chosen recipe, fixed best_params, and for GBMs the number of
   rounds determined from CV (scaled up ~10% for the larger training set), no early stopping on leaked data.
 - Train 3-5 seeds per model and average (seed ensembling).
 - Persist artifacts with joblib in artifacts/ (cleaner, feature builder, models, blend weights, metadata with
   git commit, package versions, timestamp).
 - predict: clean -> features -> predict -> blend -> smearing -> inverse log -> clip.
 - Output: outputs/validation_predictions.csv with EXACTLY columns `load_id,predicted_rate`, rows in the SAME
   order as validation_predictions_template.csv, predicted_rate rounded to 2 decimals.
 - Assertions before writing: 12,000 rows; unique ids; set equals template ids; no NaN/inf; all > 0;
   min/median/max printed; compare predicted rate-per-mile distribution with train.
 - Also write outputs/validation_predictions_diagnostics.csv with extra columns (equipment, distance, seen/unseen
   city flag, model components) for analysis; this is NOT the submission file.

DoD: validation_predictions.csv passes the scorer's validate_predictions; a test asserts the format.
```

---

### PROMPT 12: December fixed-input forecast chart

```text
Implement src/freight_rate/december.py and wire it to the Makefile target `december`.

Input: data/raw/december_chart_inputs.csv (7 columns; predicted_rate empty). Fixed: Lexington -> Fort Wayne,
360 mi, Dry Van, 32,000 lb; only date changes.

Build the full feature row for each date using the SAME pipeline as validation:
 - pickup/delivery lat/lon from the city->coordinate lookup built from train (both cities exist in train).
 - market_index / quote_signal for each December date = daily median from validation.csv rows with that date
   (label-free, available for 2025-12-01..2025-12-31). Rolling/lag features computed across Nov-Dec of validation
   plus Oct of train for continuity.
 - distance = 360 as provided; set is_distance_anomaly using the haversine of the two cities.
 - weight = 32,000 (not negative, not missing).

Output: outputs/december_chart_inputs_completed.csv with the original 7 columns, original order, original
formatting of non-prediction columns, predicted_rate rounded to 2 decimals.

Then run:
  python score.py --predictions outputs/validation_predictions.csv \
    --december-predictions outputs/december_chart_inputs_completed.csv --output-dir outputs/scorer_results

Sanity checks to print and save:
 - Predicted December curve vs last 60 days of historical Lexington->Fort Wayne Dry Van loads (rate and rate/mile).
 - Day-to-day volatility: the curve should be driven by market_index/quote_signal/day-of-week, not noise. If the
   curve is jagged, check that the model is not overfitting daily noise in quote_signal; consider using the daily
   median instead of per-load values and re-validate.
 - Compare to the Nov-Dec validation average predicted rate for 300-400 mile Dry Van loads.

DoD: scorer prints three "Validated/Created" lines with exit code 0 and outputs/scorer_results/candidate_december.png exists.
Do NOT edit score.py or the chart.
```

---

### PROMPT 13: Report (PDF or DOCX)

```text
Generate reports/final_report.pdf (reportlab) or .docx (python-docx) automatically from saved artifacts
via `make report`. Max ~4-5 pages. Sections:

1. Problem and data overview (1 paragraph + small table of the two datasets, incl. date ranges).
2. Validation and split approach (REQUIRED by the assessment):
   - why temporal forward-chaining (validation is future data, Nov-Dec), the 7-day gap, fold table,
   - why a cold-city grouped check (8 unseen cities, ~12% of validation rows),
   - leakage controls (fit-on-train-only, same-date label-free aggregates),
   - final holdout results.
3. Data-quality issues and fixes (table from eda_findings.md: negative/missing weight, missing market_index,
   distance anomalies, target outliers, unseen cities).
4. Features and model (backbone + GBM residual + blend), with the leaderboard table and a metric table
   (MAE, RMSE, MAPE, R2) on the final holdout and segment results.
5. December prediction chart: embed outputs/scorer_results/candidate_december.png EXACTLY as produced by score.py,
   plus 3-4 sentences interpreting its shape and stating limitations (no December in training history;
   holiday effects cannot be learned from 10 months).
6. Limitations and next steps (3-5 bullets; honest).

Style: clean, no filler, every number traceable to a saved artifact. Include the git commit hash and date.

DoD: the PDF/DOCX opens, includes candidate_december.png, and contains the split-approach section.
```

---

### PROMPT 14: README, reproducibility, tests, CI

```text
Finalize repo quality.

1. README.md: 60-second overview, results table, quickstart (venv, pip install -r requirements.txt, place the
   data, `make all`), expected runtime, outputs list, validation approach summary, repo layout, design decisions,
   limitations, and the exact scorer command from the assessment README.
2. `make all` runs: lint -> test -> eda artifacts -> train (CV + final) -> predict -> december -> score -> report.
   Provide `make fast` that skips Optuna (uses saved best_params.json) for a < 5 min run.
3. Tests: >= 85% coverage on cleaning/features/validation/format modules; a smoke test that runs the entire
   pipeline on a 2,000-row sample.
4. ruff + formatting; pre-commit config; GitHub Actions workflow running lint + tests on the sample data.
5. Add a MODEL_CARD.md (intended use, data, metrics, limitations, failure modes, cold-start behavior).
6. Verify a clean clone works: delete .venv and artifacts, follow the README literally, fix any gap.

DoD: fresh-clone reproduction produces byte-identical validation_predictions.csv (same seed) or documents the
tolerance if multithreading causes micro-differences.
```

---

### PROMPT 15: Loom script generator (2-3 minutes, camera on)

```text
Write reports/loom_script.md: a tight 2:30 script with timestamps and what to show on screen.

 0:00-0:15  Intro and goal (predict freight rate; 48k labeled loads, 12k future loads).
 0:15-0:50  Key findings: distance dominates; reefer/flatbed premium; market regime; Nov-Dec is future data.
 0:50-1:20  Data-quality issues and fixes: negative/missing weight, missing market_index, distance anomalies,
            target outliers, 8 unseen cities.
 1:20-1:50  Validation approach: forward-chaining temporal CV + cold-city check + final holdout; why not random split.
 1:50-2:15  Model choice: linear backbone + GBM residual + blend; why log target; results (MAE, MAPE, R2).
 2:15-2:45  Code walkthrough: show cleaning.py, features.py (no leakage rule), validation.py, then December chart.

Include 5 likely follow-up questions with crisp answers (e.g., "why not random split?", "how do you handle
unseen cities?", "what's the biggest risk in December?"). Keep sentences short and speakable.
```

---

## 4. Enhancement prompts (after the base solution is locked and committed)

Run these one at a time, **always with before/after OOF numbers**; revert anything that doesn't help.

### E1: Uncertainty and prediction intervals
```text
Add split-conformal prediction intervals on log(rate) using the most recent temporal fold as calibration.
Report empirical coverage for nominal 80%/90% by equipment and distance bucket, plot interval width over the
December curve, and add `p10,p90` to outputs/validation_predictions_diagnostics.csv (NOT the submission file).
```

### E2: Lane graph / embeddings for unseen cities
```text
Learn a smooth city-effect surface instead of discrete city stats: fit a Gaussian-process or kernel-ridge on
residual log rate-per-mile over (lat, lon) of pickup and delivery, trained on train residuals. Evaluate on
cold-city CV vs FS_GEO. Keep only if cold-city MAPE improves without hurting seen lanes.
```

### E3: Market-regime nowcasting
```text
Test whether adding smoothed market_index state (Kalman or exponentially weighted with several half-lives) and
its interaction with distance/equipment lowers F4 error. Also test lagged-by-k variants to quantify how much of
the gain is same-day information versus persistent regime.
```

### E4: Recency weighting and concept drift
```text
Add exponential time-decay sample weights (half-life grid 30/60/90/180 days) and a sliding-window variant.
Plot error by month for each. Adopt the setting that wins on F4 and the final holdout; document the tradeoff.
```

### E5: Stacking with a meta-learner
```text
Replace the fixed blend with a constrained stacker (ridge / small LightGBM on OOF predictions + equipment + distance
bucket). Use nested temporal CV to avoid optimistic bias. Compare vs NNLS blend on the final holdout.
```

### E6: Target and loss experimentation
```text
Compare: log(rate), log(rate/distance), Box-Cox, rate-per-mile with distance as sample_weight, Tweedie/Gamma
objective in dollars, and quantile (median) regression. Evaluate on all metrics; produce a metric x objective table
and pick the recipe robust across MAE, RMSE and MAPE.
```

### E7: Explainability pack
```text
Generate reports/explainability.md: global SHAP, per-equipment SHAP, ICE/PDP for distance/weight/market_index,
and 5 worked "why this price" examples (short haul, long haul, reefer, flatbed, unseen-city lane).
```

### E8: Productionization
```text
Add a FastAPI /predict endpoint (pydantic schema mirroring validation.csv, batch + single), model versioning from
artifacts/metadata.json, structured logging, input drift checks (PSI on distance, weight, market_index), a Dockerfile,
and a /health route. Add a load test snippet and a README section on deployment.
```

### E9: Experiment tracking
```text
Integrate MLflow (local file store): log params, fold metrics, OOF artifacts, figures and the final model.
Add `make mlflow-ui`. Ensure the final submission run is tagged "final".
```

### E10: Robustness and red-team review
```text
Act as a skeptical reviewer. Audit the repo for leakage (every .fit call), non-determinism, silent row drops, hardcoded
paths, off-by-one date gaps, and mismatches between CV-time and inference-time feature computation. Produce
reports/audit.md with findings and fixes, then apply fixes and re-run tests.
```

---

## 5. Final QA gate (run before submitting)

```text
Execute the full checklist and report PASS/FAIL with evidence for each:

[ ] validation_predictions.csv: exactly `load_id,predicted_rate`; 12,000 rows; ids TE-000001..TE-012000; same order as
    template; all finite and > 0; rounded to 2 decimals
[ ] December file: original 7 columns/order; 31 daily rows; scorer exit code 0; candidate_december.png exists
[ ] Same feature code path used for CV, validation, and December (no duplicated logic)
[ ] No fit on validation/future data; Cleaner/FeatureBuilder fit inside each CV fold
[ ] Temporal CV table + cold-city CV table + final holdout metrics are in the report
[ ] Report includes: split/validation approach, data-quality fixes, model rationale, candidate_december.png
[ ] README: fresh-clone run works; run instructions + dependencies pinned; scorer command included
[ ] GitHub repo is public/accessible; no raw data licensing issues (use .gitignore or sample)
[ ] Loom: camera on, 2-3 minutes, covers findings, data-quality, model reasoning, split approach, code walkthrough
[ ] All tests pass; ruff clean; seed fixed; artifacts versioned in metadata
```

---

## 6. Expectations and honest risks (read once)

- **Metric is undisclosed**; that's why every prompt reports MAE, RMSE, MAPE and R² and why the log-target model is bias-corrected for dollar scale.
- **Distance dominates**, so most of the achievable accuracy is "easy"; the differentiators are handling the ~1% anomalous rows, the equipment × distance curve, the market regime, and not collapsing on the 12% of validation rows with unseen cities.
- **December is extrapolation**: there is no December in training. The chart's shape depends on how `market_index`/`quote_signal` behave in Dec (available from `validation.csv`). State this limitation plainly in the report rather than over-claiming.
- **Do not tune to the final holdout repeatedly**; use it once to confirm the recipe.
