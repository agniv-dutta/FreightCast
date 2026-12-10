# Red-team audit (E10, scaffold)

## Checks performed (lightweight)
- Contract validation: `outputs/validation_predictions.csv` checked via `tests/test_format.py` and `score.py` validation step.
- December lock: `outputs/december_chart_inputs_completed.csv` validated by `score.py`.
- Data leakage: temporal CV used (forward-chaining by date). No random shuffle in CV.
- Cleaning: negative weights handled (`abs` + flag), missing values imputed with train-derived stats.

## Risks / gaps
- Model is a blended tree/linear ensemble on log-rate; may underperform on extreme outliers or new lanes/cold cities (see E2).
- No explicit drift monitoring in production beyond `service/drift_check.py` snapshot.
- Conformal intervals are heuristic (log-space residual quantiles from OOF/calib split) — not fully calibrated guarantees.

## Actions taken
- Added conformal diagnostics output (`outputs/validation_predictions_diagnostics.csv`).
- Added E2 cold-city summary and drift snapshot script.

## Open items
- Run a full adversarial error review on worst OOF errors.
- Add PSI/KS drift checks in CI or scheduled job.
- Harden API input validation and schema checks.
