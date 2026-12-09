# Error Analysis (scaffold)

## Validation prediction sanity
- rows: 12000
- min/median/max: 214.98 / 2006.95 / 6404.86
- train rate min/median/max: 57.22 / 2030.76 / 25533.00

## Notes
- Validation labels are not available in this dataset; OOF-based residual/error plots require CV predictions saved during training.
- Next: save OOF preds per fold in `cv_train.py`, then compute residuals, segments, SHAP (if time), and perturbation checks.