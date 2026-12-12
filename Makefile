.PHONY: setup test lint eda train predict december score report all fast verify mlflow-up mlflow-ui

setup:
	python -m venv .venv
	.venv\\Scripts\\python -m pip install --upgrade pip
	.venv\\Scripts\\pip install -r requirements.txt
	.venv\\Scripts\\pip install -e .

test:
	.venv\\Scripts\\python -m pytest -q

lint:
	.venv\\Scripts\\python -m ruff check src tests || true

eda:
	.venv\\Scripts\\python -m freight_rate.io

train:
	.venv\\Scripts\\python -m freight_rate.cv_train

predict:
	.venv\\Scripts\\python -c "from freight_rate.cv_train import run_cv_and_train_final; run_cv_and_train_final()"

december:
	.venv\\Scripts\\python -m freight_rate.december

score:
	.venv\\Scripts\\python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv --output-dir outputs/scorer_results

report:
	.venv\\Scripts\\python -m freight_rate.make_report_docx
	.venv\\Scripts\\python -m freight_rate.make_report_pdf

explain:
	.venv\\Scripts\\python -m freight_rate.e7_pdp_ice
	.venv\\Scripts\\python -m freight_rate.e7_explainability_pack

all: lint test eda train december score explain report

fast:
	.venv\\Scripts\\python -m pytest -q

verify:
	.venv\\Scripts\\python scripts/verify_deliverables.py

mlflow-up:
	docker compose -f docker-compose.mlflow.yml up -d

mlflow-ui:
	docker compose -f docker-compose.mlflow.yml up -d
	python -m webbrowser http://localhost:5000
