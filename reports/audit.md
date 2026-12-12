# Deliverables Audit

Status is based on the corresponding verifier check. R1 is accepted as a specific environment/input exception and is not represented as completed.

| Verify ID | Status | Test / Evidence | Justification / Notes |
|---|---|---|---|
| Q1 | Fixed | `reports/e6_quantile_results.csv` | Quantile loss and coverage rows present. |
| Q2 | Fixed | `reports/e6_cqr_coverage.csv` | Overall, equipment, and distance-group coverage present. |
| Q3 | Fixed | `reports/e6_q50_blend_decision.md` | Decision includes the required with/without-q50 table and ADOPT/REJECT conclusion. |
| X1 | Fixed | `tests/test_e7_narrative_sources.py` | Full-train lane ranking and all lane figures verified. |
| X2 | Fixed | `reports/figures/e7_pdp_band_log_distance.png` | All required PDP/ICE and interaction figures exist. |
| S1 | Fixed | `loadtest/results/summary.md` | Real 60-second Locust run; raw CSVs are saved. |
| S2 | Fixed | `reports/drift_run.json` | Baseline and market-index-shift scenarios include per-feature PSI and exit codes. |
| S3 | Fixed | `tests/test_ratelimit.py` | 101 valid requests, Retry-After assertion, and separate key buckets. |
| M1 | Fixed | `docker-compose.mlflow.yml` | Compose service and both Makefile targets are present. |
| M2 | Fixed | `reports/mlflow_runs_export.csv` | Export contains a parent, four fold children, and an Optuna child. |
| M3 | Fixed | `docs/mlflow_registry.txt` | Local MLflow registry has `freight-rate` with `champion` alias. |
| M4 | Fixed | `tests/test_mlflow_logging.py` | Nested-run metrics and parent linkage tests pass. |
| R1 | Accepted | `docs/KNOWN_LIMITS.md` | A clean Git archive lacks ignored `train_test.csv` and `validation.csv`; config raises the exact recorded `FileNotFoundError`. PowerShell also reports the exact `make` `CommandNotFoundException`. A clean `make all` hash comparison cannot be produced here. |
| A1 | Fixed | `scripts/verify_deliverables.py` | Audit entries use only Fixed rows with evidence references or the justified Accepted exception above. |
| G1 | Fixed | `outputs/scorer_results/` | Scorer exits zero on current outputs. |
| G2 | Fixed | `tests/` | Full suite is run by the verification script. |
