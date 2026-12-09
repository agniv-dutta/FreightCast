.PHONY: setup test lint eda train predict december score report all fast

setup:
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt && pip install -e .

test:
	pytest -q

lint:
	ruff check src tests || true

eda:
	python -m freight_rate.io

train:
	python -m freight_rate.train --config final

predict:
	python -m freight_rate.predict --split validation

december:
	python -m freight_rate.december

score:
	python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv --output-dir outputs/scorer_results

report:
	python -m freight_rate.report

all: lint test eda train predict december score report

fast: lint test
	echo "fast placeholder"
