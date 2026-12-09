# Model Card (freight-rate-ml)

## Intended use
Predict posted freight rate (USD) for loads given lane/equipment/weight/date context (tabular regression). Intended for assessment/demo use.

## Data
- Train: `data/raw/train_test.csv` (2025-01-01..2025-10-31), 48k rows.
- Validation (unlabeled): `data/raw/validation.csv` (2025-11-01..2025-12-31), 12k rows.
- December fixed chart inputs: `data/raw/december_chart_inputs.csv`.

## Metrics
Reported via temporal CV and holdout in `reports/` (see baseline results). Final scorer metric is undisclosed by provider; evaluate robustness across MAE/RMSE/MAPE/R2.

## Limitations
- Short history (10 months), no December in train (extrapolation risk).
- 8 unseen cities in validation require geometry-first generalization.
- Some data quality issues (negative/missing weights, missing market_index, distance anomalies) require careful cleaning.
- Current baseline in repo is a simple median model placeholder; improved models (LightGBM/CatBoost, blending) are scaffolded but not fully tuned in this pass.

## Failure modes
- Poor performance on cold-start lanes/cities far from training distribution.
- Sensitivity to market regime shifts (Nov–Dec).
- Outliers and anomalous distances may degrade accuracy.

## Ethical notes
This is a technical demo; do not use directly for pricing decisions without validation and monitoring.
