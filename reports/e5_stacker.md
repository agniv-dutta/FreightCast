# E5: Real nested-by-fold stacker (Ridge meta)

Base columns: ['pred_logridge', 'pred_loghgb', 'pred_loglgb', 'pred_hgb_ensem3']

## Metrics (OOF)
- Fit-on-all OOF: MAE=121.41, RMSE=627.56, MAPE=5.41%, R2=0.8300
- Fold-wise meta OOF: MAE=124.15, RMSE=628.54, MAPE=5.49%, R2=0.8295

Artifacts: `reports/e5_stacker_summary.json`, `outputs/e5_stacker_oof_predictions.csv`.