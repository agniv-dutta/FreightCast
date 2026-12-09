# freight-rate-ml

## Overview
Reproducible freight rate prediction pipeline (scaffold). See `docs/FREIGHT_RATE_IDE_PROMPTS.md` for the full prompt playbook.

## Setup
- Python 3.10+
- Create venv and install:
  - `python -m venv .venv`
  - `. .venv/Scripts/activate` (Windows PowerShell) or activate accordingly
  - `pip install -r requirements.txt`
  - `pip install -e .`

## Data placement
Put raw files in `data/raw/` (accepted names include `train_test.csv` or `train-test.csv`, `validation.csv`, `december-chart-inputs.csv`).

## Run (make all)
- `make all` (or run steps individually)

## Repo layout
See repository tree in project root.

## Validation strategy
To be documented after EDA and modeling.

## Results
To be filled after runs.

## Reproducibility
- Seed set in `src/freight_rate/config.py` (`SEED=42`).

## Limitations
- Scaffold stage only.
