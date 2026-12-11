# E2: Kernel ridge city/geo surface experiment (fast)

KernelRidge (RBF) trained on a subsampled train split to predict RPM, evaluated on train tail holdout.

## Summary

```json
{
  "holdout_rows": 4800,
  "train_fit_rows_used": 12000,
  "baseline_global_median_rpm_mae": 0.2627002846425581,
  "kernel_ridge_rbf_mae": 0.18052207233472806,
  "note": "Fast KernelRidge (subsampled train) on coords+distance predicting RPM, evaluated on train tail holdout."
}
```

Artifacts: `reports/e2_kernel_surface_summary.json`.