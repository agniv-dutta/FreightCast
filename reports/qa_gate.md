# QA Gate (Prompt 15 / run evidence)

## Environment
- Repo: FreightCast (Windows). Use `.venv` and `pip install -r requirements.txt` + `pip install -e .`.
- Seed: `SEED=42` in `src/freight_rate/config.py`.
- Raw data expected in `data/raw/` (gitignored).

## One-command / scripted run (Prompt 14)
- `python scripts/run_all.py` runs: pytest, cv_train, december, scorer validation+chart, plot/error/prompt10/conformal/perturb/shap, E2–E7/E9/drift checks, report builds (DOCX/PDF). Evidence: `reports/run_all_evidence.md` (last run UTC recorded there).

## Automated checks (evidence)
- `pytest -q`: **9 passed** (see `reports/run_all_evidence.md`).
- `python -m freight_rate.cv_train`: PASS (artifacts, OOF, `outputs/validation_predictions.csv`).
- `python -m freight_rate.december`: PASS (`outputs/december_chart_inputs_completed.csv`).
- `python score.py ...`: PASS (validated 12,000 + 31 rows, chart written to `outputs/scorer_results/candidate_december.png`).
- Reports/figures regenerated: `reports/final_report.docx/.pdf`, `reports/error_analysis.md`, `reports/prompt10_*.csv/.md`, `reports/figures/oof_*.png`.

## Checklist
- [x] `outputs/validation_predictions.csv` format matches contract (tests + `score.py` validation in pipeline).
- [x] December predictions validated by scorer; chart generated.
- [x] Temporal CV + OOF artifacts produced (`outputs/oof_predictions.csv`, `artifacts/model_artifacts.joblib`).
- [x] OOF error plots + Prompt 10 segment/worst tables + error analysis markdown produced.
- [x] E1 conformal diagnostics generated (`outputs/validation_predictions_diagnostics.csv`, `reports/e1_conformal.*`).
- [x] E2–E7 scaffold/partial runs executed and artifacts written (see `reports/e2_*`, `e3_*`, `e4_*`, `e5_*`, `e6_*`, `explainability.md`).
- [x] E8 service files present (`service/app.py`, Dockerfile, requirements, drift check) + `reports/drift_snapshot.json`.
- [x] E9 MLflow note (`reports/mlflow_note.json`).
- [x] E10 red-team scaffold (`reports/red_team_audit.md`).
- [x] `scripts/run_all.py` completed end-to-end in this workspace (see `reports/run_all_evidence.md`). Formal clean-clone `make all` proof not separately documented here.
- [ ] Full playbook EDA notebook depth beyond current files (see `notebooks/01_eda.ipynb`, `reports/eda_findings.md`) — reviewed as sufficient for current iteration unless stricter sign-off required.

## Key artifacts
- Predictions: `outputs/validation_predictions.csv`, `outputs/december_chart_inputs_completed.csv`
- Scorer: `outputs/scorer_results/candidate_december.png`
- Models: `artifacts/model_artifacts.joblib`, `outputs/oof_predictions.csv`
- Reports: `reports/final_report.md/.docx/.pdf`, `reports/model_comparison.md`, `reports/error_analysis.md`, `reports/prompt10_summary.md`, `reports/run_all_evidence.md`
