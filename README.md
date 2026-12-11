# freight-rate-ml

## Overview
Reproducible freight rate prediction pipeline with temporal validation, cleaning, feature engineering, and scoring. Modeling includes Ridge + HGB ensembles with OOF blend/bias selection (LightGBM used when installed). See `reports/final_report.md`, `reports/model_comparison.md`.

## Setup
- Python 3.10+
- `python -m venv .venv`
- Windows: `.venv\Scripts\activate`
- `pip install -r requirements.txt`
- `pip install -e .`

## Data placement
Place raw files in `data/raw/` (gitignored):
- `train_test.csv` (or `train-test.csv`)
- `validation.csv`
- `december_chart_inputs.csv` (or `december-chart-inputs.csv`)
- `validation-predictions-template.csv` (optional order check)

## Run (key commands)
- Train + CV + final artifacts + validation preds: `python -m freight_rate.cv_train` (uses Optuna tuning for HGB/LGB on fold 1 when `optuna` is installed; set trials via code/API if desired)
- December completion: `python -m freight_rate.december`
- Score (contract check + chart): `python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv --output-dir outputs/scorer_results`
- OOF error plots: `python -m freight_rate.plot_error_analysis` (writes `reports/figures/oof_*.png`)
- Error analysis MD: `python -m freight_rate.error_analysis`
- Prompt 10 artifacts (tables + summary): `python -m freight_rate.prompt10_artifacts`
- Conformal diagnostics (E1): `python -m freight_rate.conformal_intervals` → `outputs/validation_predictions_diagnostics.csv`, `reports/e1_conformal.*`
- Reports: `python -m freight_rate.make_report_docx`, `python -m freight_rate.make_report_pdf`
- Optional end-to-end helper: `python scripts/run_all.py` (runs tests + core steps + report builds)

## Key outputs
- `outputs/validation_predictions.csv` (required submission format)
- `outputs/december_chart_inputs_completed.csv`
- `outputs/oof_predictions.csv`
- `outputs/scorer_results/candidate_december.png`
- `artifacts/model_artifacts.joblib`, `artifacts/tuned_params.json` (Optuna summary when used)
- Reports: `reports/final_report.md/.docx/.pdf`, `reports/model_comparison.md`, `reports/error_analysis.md`, `reports/prompt10_summary.md`, `reports/eda_findings.md`

## Validation strategy
Forward-chaining temporal CV (see `reports/split_design.md`). Cold-start cities in validation require geometry-first features and fallbacks.

## Reproducibility
Seed fixed in `src/freight_rate/config.py` (`SEED=42`). Artifacts saved under `artifacts/`. Use the same Python env and raw data files for comparable runs.

## Limitations
Short history, December extrapolation risk, unseen geographies, and model complexity vs data noise; see `reports/final_report.md` and `reports/red_team_audit.md`.
