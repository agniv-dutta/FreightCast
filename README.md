# freight-rate-ml

## Overview
Reproducible freight rate prediction pipeline (baseline + sklearn HGB path) with temporal validation, cleaning, feature engineering, and scoring.

## Setup
- Python 3.10+
- `python -m venv .venv`
- Windows: `.venv\Scripts\activate`
- `pip install -r requirements.txt`
- `pip install -e .`

## Data placement
Place raw files in `data/raw/`:
- `train_test.csv` (or `train-test.csv`)
- `validation.csv`
- `december_chart_inputs.csv` (or `december-chart-inputs.csv`)
- `validation-predictions-template.csv` (for order checks)

## Run
- Train + CV + final artifacts + validation preds: `python -m freight_rate.cv_train`
- December completion: `python -m freight_rate.december`
- Score: `python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv --output-dir outputs/scorer_results`
- Reports: `python -m freight_rate.make_report_docx` and `python -m freight_rate.make_report_pdf`

## Key outputs
- `outputs/validation_predictions.csv`
- `outputs/december_chart_inputs_completed.csv`
- `outputs/scorer_results/candidate_december.png`
- `reports/final_report.docx`, `reports/final_report.pdf`, `reports/model_comparison.md`, `reports/baseline_results.md`

## Validation strategy
Forward-chaining temporal CV (see `reports/split_design.md`). Cold-start cities in validation require geometry-first features and fallbacks.

## Reproducibility
Seed fixed in `src/freight_rate/config.py` (`SEED=42`). Artifacts saved under `artifacts/`.

## Limitations
Short history, extrapolation to December, unseen cities, and current model is a baseline sklearn HGB path (see `reports/final_report.md`).
