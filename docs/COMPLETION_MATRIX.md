# Completion Matrix

Every row below names the corresponding ID emitted by `scripts/verify_deliverables.py`. The current verification output and artifacts are authoritative; R1 is an explicit documented exception in [KNOWN_LIMITS.md](KNOWN_LIMITS.md).

| Verify ID | Deliverable | Implementation and evidence | Status |
|---|---|---|---|
| Q1 | Quantile model pinball loss and coverage rows | `src/freight_rate/e6_quantiles.py`; `reports/e6_quantile_results.csv` | Fixed |
| Q2 | CQR group coverage | `src/freight_rate/e6_quantiles.py`; `reports/e6_cqr_coverage.csv` | Fixed |
| Q3 | q50 blend decision | `reports/e6_q50_blend_decision.md`; `tests/test_e6_cqr_coverage.py` | Fixed |
| X1 | Full-train lane counts, OOF plots, date-specific SHAP, sourced narratives | `src/freight_rate/e7_explainability_pack.py`; `reports/e7_lane_selection.csv`; `reports/e7_narrative_values.json`; `tests/test_e7_narrative_sources.py` | Fixed |
| X2 | PDP/ICE bands and interaction figures | `src/freight_rate/e7_explainability_pack.py`; `reports/figures/e7_pdp_band_*.png`; `reports/figures/e7_interaction_*.png` | Fixed |
| S1 | Measured `/predict` single and batch load test | `loadtest/locustfile.py`; `loadtest/results/summary.md`; raw `loadtest/results/stats*.csv` | Fixed |
| S2 | Train-vs-validation PSI and deliberately shifted validation | `scripts/drift_check.py`; `reports/drift_run.json` | Fixed |
| S3 | 100/min limit, 101 requests, Retry-After and independent key buckets | `service/app.py`; `tests/test_ratelimit.py` | Fixed |
| M1 | MLflow Compose service and Make targets | `docker-compose.mlflow.yml`; `Makefile` (`mlflow-up`, `mlflow-ui`) | Fixed |
| M2 | Parent, four fold-child, and Optuna-child MLflow export | `scripts/mlflow_evidence.py`; `reports/mlflow_runs_export.csv` | Fixed |
| M3 | Registered `freight-rate` model with `champion` alias | `src/freight_rate/tracking.py`; `docs/mlflow_registry.txt` | Fixed |
| M4 | MLflow nested-run logging tests | `src/freight_rate/tracking.py`; `tests/test_mlflow_logging.py` | Fixed |
| R1 | Clean-clone `make all` and reproducibility evidence | Exception details and exact errors in `docs/KNOWN_LIMITS.md` | Accepted — clean clone lacks ignored training/validation CSVs; GNU Make is unavailable |
| A1 | Audit rows with test/evidence references or accepted rationale | `reports/audit.md` | Fixed |
| G1 | Scorer execution | `score.py`; `outputs/scorer_results/` | Fixed |
| G2 | Full test suite | `tests/`; verifier output | Fixed |
