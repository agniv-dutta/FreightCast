# E1: Conformal-style intervals (implemented)

## Method
- Compute log residuals `r = log(y) - log(pred)` on OOF calibration rows (prefer fold F4 if present, else all OOF).
- Use quantiles `q_lo = Q_{alpha/2}(r)`, `q_hi = Q_{1-alpha/2}(r)`.
- For any prediction `p`, interval is `[exp(log(p)+q_lo), exp(log(p)+q_hi)]`.

## Report
```json
{
  "alpha": 0.1,
  "q_lo_log_resid": -0.13367951857558635,
  "q_hi_log_resid": 0.04764422598553235,
  "pred_col": "pred_blend_best_biascorr",
  "calib_rows": 9523,
  "coverage_calib": 0.8998214848262103,
  "note": "Intervals are log-space conformal-style quantiles from OOF calibration (not guaranteed coverage on validation)."
}
```

Artifacts: `outputs/validation_predictions_diagnostics.csv`, `reports/e1_conformal_report.json`.