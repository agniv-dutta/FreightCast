# QA Gate (Prompt 15 / run evidence)

## Environment
- Repo: FreightCast (Windows). Use `.venv` and `pip install -r requirements.txt` + `pip install -e .`.
- Seed: `SEED=42` in `src/freight_rate/config.py`.
- Raw data expected in `data/raw/` (gitignored).

## One-command / scripted run (Prompt 14)
- `python scripts/run_all.py` runs: pytest, cv_train, december, scorer validation+chart, error/prompt10/conformal/perturb/shap, E2–E7/E9/drift checks, report builds (DOCX/PDF). Evidence: `reports/run_all_evidence.md`.

## Automated checks (evidence)
- `pytest -q`: **9 passed** (see `reports/run_all_evidence.md`).
- `python -m freight_rate.cv_train`: PASS (artifacts, OOF, `outputs/validation_predictions.csv`).
- `python -m freight_rate.december`: PASS (`outputs/december_chart_inputs_completed.csv`).
- `python score.py ...`: PASS (validated 12,000 + 31 rows, chart written to `outputs/scorer_results/candidate_december.png`).
- Reports/figures regenerated: `reports/final_report.docx/.pdf`, `reports/error_analysis.md`, `reports/prompt10_*.csv/.md`, `reports/figures/oof_*.png`, `reports/explainability.md`, `reports/e5_stacker.*`, `reports/e6_objectives_grid.*`.

## Checklist (status)
- [x] `outputs/validation_predictions.csv` format matches contract (tests + `score.py` validation in pipeline).
- [x] December predictions validated by scorer; chart generated.
- [x] Temporal CV + OOF artifacts produced (`outputs/oof_predictions.csv`, `artifacts/model_artifacts.joblib`).
- [x] OOF error plots + Prompt 10 segment/worst tables + error analysis markdown produced.
- [x] E1 conformal diagnostics generated (`outputs/validation_predictions_diagnostics.csv`, `reports/e1_conformal.*`).
- [x] E2 kernel surface + city-effect artifacts present.
- [x] E3 regime stats + EMA smoothing artifacts present; EMA documented as proxy (not full Kalman).
- [x] E4 recency weighting + weighted CV integration experiment artifacts present; decay weights integrated into `cv_train` (optional/defaulted).
- [x] E5 fold-wise Ridge stacker run artifacts present; fold-wise stacker also attempted in OOF selection inside `cv_train` when beneficial.
- [x] E6 objectives grid expanded (includes inline raw-target HGB CV attempt, `e6_quantile_p50` run) + documented alternatives.
- [x] E7 explainability pack expanded (global SHAP table, per-equipment, worked examples, SHAP global figure, PDP/ICE proxy figures).
- [x] E8 service validation (`service/app.py`) + load test notes template present (`docs/load_test_notes.md`) + drift snapshot (`reports/drift_snapshot.json`) + scheduled drift workflow (`.github/workflows/drift_schedule.yml`).
- [x] E9 local MLflow-like log helper + run log JSON present (`src/freight_rate/mlflow_log.py`, `reports/mlflow_run_log.json`).
- [x] E10 red-team audit updated (`reports/red_team_audit.md`).
- [x] `scripts/run_all.py` completed end-to-end in this workspace (see `reports/run_all_evidence.md`).

## Key artifacts
- Predictions: `outputs/validation_predictions.csv`, `outputs/december_chart_inputs_completed.csv`
- Scorer: `outputs/scorer_results/candidate_december.png`
- Models: `artifacts/model_artifacts.joblib`, `outputs/oof_predictions.csv`
- Reports: `reports/final_report.md/.docx/.pdf`, `reports/model_comparison.md`, `reports/error_analysis.md`, `reports/prompt10_summary.md`, `reports/run_all_evidence.md`
