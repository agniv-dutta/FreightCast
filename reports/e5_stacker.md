# E5: Real nested-by-fold stacker (Ridge meta)

Base columns: ['pred_logridge', 'pred_loghgb']

## Metrics (OOF)
- Fit-on-all OOF: MAE=121.24, RMSE=627.52, MAPE=5.39%, R2=0.8300
- Fold-wise meta OOF: MAE=123.82, RMSE=628.41, MAPE=5.47%, R2=0.8295

Artifacts: `reports/e5_stacker_summary.json`, `outputs/e5_stacker_oof_predictions.csv`.