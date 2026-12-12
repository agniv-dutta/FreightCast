# Q50 blend decision

The final labeled holdout is F4 (September-October); temporal CV reports the mean of the fold-wise temporal evaluations. NNLS and Ridge stacker meta-models are fit only on earlier out-of-fold predictions dated before each evaluation fold.

CQR calibration: F3 (2025-08-01 through 2025-09-30); final holdout: F4 (2025-10-01 through 2025-10-31).

Pipeline setting: Q50 blend is ADOPT; config.USE_Q50_BLEND=True.

| Evaluation | Method | Q50 member | MAE | MAPE | RMSE | R2 | Folds |
|---|---|---|---:|---:|---:|---:|---|
| temporal CV | NNLS | with q50 | 135.5279 | 5.8850 | 647.1282 | 0.820507 | F2, F3, F4 |
| temporal CV | NNLS | without q50 | 142.7861 | 5.9025 | 650.1972 | 0.818800 | F2, F3, F4 |
| temporal CV | Stacker | with q50 | 114.2831 | 5.2331 | 639.0163 | 0.824976 | F2, F3, F4 |
| temporal CV | Stacker | without q50 | 116.1318 | 5.0108 | 640.7235 | 0.824039 | F2, F3, F4 |
| final holdout | NNLS | with q50 | 148.3764 | 6.3179 | 645.7870 | 0.820923 | F4 |
| final holdout | NNLS | without q50 | 158.0470 | 6.7194 | 648.9354 | 0.819173 | F4 |
| final holdout | Stacker | with q50 | 109.2763 | 4.8937 | 633.5929 | 0.827622 | F4 |
| final holdout | Stacker | without q50 | 115.0336 | 5.1436 | 634.9992 | 0.826856 | F4 |

Decision: **ADOPT** q50 in the NNLS and stacker blend only when MAE improves for both methods on both temporal CV and the final holdout.