# Red-team audit (E10)

## Contract and data integrity checks
- `outputs/validation_predictions.csv` validated by `tests/test_format.py` and `score.py` (12,000 rows, template order, finite > 0).
- `outputs/december_chart_inputs_completed.csv` validated by `score.py` (31 rows, 2025-12-01..31, numeric preds > 0).
- Temporal CV only (no random split). Leakage risk mitigated by forward-chaining folds and fit-on-train cleaning/features.

## Model/serving risks
- Blend/ensemble can overfit noise on short history; residual stage is guarded and may be inactive.
- Cold cities/geos: rely on geometry features and fallbacks; E2 artifacts document surrogate behavior.
- API (`service/app.py`) now validates key fields via Pydantic; still needs auth/rate limits for production.

## Drift and monitoring (lightweight)
- `service/drift_check.py` writes `reports/drift_snapshot.json` (train vs val means/counts). Extend with PSI/KS if needed.

## Actions taken
- E1 conformal diagnostics (`outputs/validation_predictions_diagnostics.csv`, `reports/e1_conformal.*`).
- E2 kernel/geo experiment artifacts (`reports/e2_kernel_surface.*`).
- E3 regime + EMA smoothing artifacts.
- E4 recency weighting demos + weighted CV experiments.
- E6 objective experiments (raw-target HGB CV) logged.

## Open items
- Deeper adversarial slice review (worst OOF by lane/equipment) and targeted fixes.
- Production drift monitoring + alerting.
- Security review of API deployment (auth, input limits, logging).
