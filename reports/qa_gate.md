# QA Gate (updated)

## Automated checks (run)
- `pytest -q`: 9 passed (see latest run).
- `python -m freight_rate.cv_train`: completed (writes artifacts, OOF, validation preds).
- `python -m freight_rate.december`: completed.
- `python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv --output-dir outputs/scorer_results`: validated (per scorer output in run logs).
- Reports generated: `reports/final_report.docx`, `reports/final_report.pdf`, `reports/error_analysis.md`, `reports/perturbation_tests.md`, figures in `reports/figures/`.

## Checklist (best effort)
- [x] validation_predictions.csv format matches contract (checked by tests + scorer validation step in pipeline)
- [x] December file validated by scorer; chart generated
- [x] OOF + error plots + perturbation scaffold produced
- [ ] Full EDA notebook with all required figures/tables (still minimal)
- [ ] Full polished artifact-rich PDF/DOCX beyond current generated summary (partial)
- [ ] Clean-environment `make all` fully verified end-to-end (script `scripts/run_all.py` added; not a formal clean clone proof)

Artifacts to review: `outputs/validation_predictions.csv`, `outputs/december_chart_inputs_completed.csv`, `outputs/scorer_results/candidate_december.png`, `reports/model_comparison.md`, `reports/error_analysis.md`, `reports/perturbation_tests.md`.
