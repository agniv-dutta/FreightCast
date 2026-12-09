# QA Gate (Prompt 15 checklist) - recorded

- [ ] validation_predictions.csv: exactly `load_id,predicted_rate`; 12000 rows; ids TE-000001..TE-012000; same order as template; all finite and > 0; rounded to 2 decimals
  - Evidence: `outputs/validation_predictions.csv` exists (written by `cv_train.py`), `tests/test_format.py` passed previously. (Re-run recommended.)
- [ ] December file: original 7 columns/order; 31 daily rows; scorer exit code 0; candidate_december.png exists
  - Evidence: `outputs/december_chart_inputs_completed.csv`, `outputs/scorer_results/candidate_december.png`, scorer run showed validated lines.
- [ ] Same feature code path used for CV, validation, and December
  - Partial: `Cleaner`/`FeatureBuilder` used in `cv_train.py`, `predict` flow, and `december.py` (with coordinate lookup). Needs full audit.
- [ ] No fit on validation/future data; Cleaner/FeatureBuilder fit inside each CV fold
  - Implemented in `cv_train.py` loop (fit on fold-train only). Needs confirmation across all paths.
- [ ] Temporal CV table + cold-city CV table + final holdout metrics in report
  - Present: `reports/baseline_results.md`, `reports/model_comparison.md`, `reports/split_design.md`. Cold-city CV table not fully populated.
- [ ] Report includes split/validation approach, data-quality fixes, model rationale, candidate_december.png
  - `reports/final_report.md/.docx/.pdf` include these sections (PDF/DOCX generated).
- [ ] README has run instructions + deps pinned + scorer command
  - `README.md` updated.
- [ ] Tests pass; ruff clean (target)
  - `pytest -q` passed (9 passed) in recent runs. Ruff not enforced clean in all files.
- [ ] Reproducibility notes
  - Seed set in `config.py` (`SEED=42`). Byte-identical outputs not formally proven.

Notes: This is a best-effort recorded gate; some items require manual verification/reruns in a clean environment.
