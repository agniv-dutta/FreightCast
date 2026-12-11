# E4: Weighted CV experiment (decay sample weights)

Half-life: 60 days, weights `w = 0.5^(days_old/half_life)` clipped to >=0.01.

## Mean metrics by weighted flag

 weighted        mae       rmse     mape       r2
    False 132.831633 626.531515 5.720039 0.829219
     True 131.863460 626.395723 5.684146 0.829325

Artifacts: `reports/e4_weighted_cv_results.csv`, `reports/e4_weighted_cv_summary.json`.