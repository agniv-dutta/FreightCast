# Split Design (PROMPT 6)

## Primary: forward-chaining temporal CV (train_test.csv)
- Gap: 7 days between train max date and validation min date (intended). Folds:
  - F1: train <= 2025-04-30 -> validate 2025-05-01..2025-05-31
  - F2: train <= 2025-05-31 -> validate 2025-06-01..2025-07-31
  - F3: train <= 2025-07-31 -> validate 2025-08-01..2025-09-30
  - F4: train <= 2025-08-31 -> validate 2025-09-01..2025-10-31 (most recent; weight higher in selection)
- Rationale: validation is future (Nov–Dec in provided split context); random CV leaks time. Forward chaining mimics forecasting.

## Cold-start (city-grouped)
- GroupKFold-style holdout by cities (hold out a set of cities entirely for pickup/delivery) to mimic unseen cities in validation. Metrics reported separately for rows touching held-out cities.

## Metrics
- MAE ($), RMSE ($), MAPE (%), R2 (plus extended metrics can be added: sMAPE, median APE, RMSLE, bias%, P90 APE).

## Notes
- Cleaner/FeatureBuilder must be fit inside each fold using only fold-train rows (to be enforced in CV runner).
