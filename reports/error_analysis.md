# Error Analysis

## Plots (saved)
- `reports/figures/oof_residuals_vs_pred.png`
- `reports/figures/oof_abs_error_by_equipment.png`
- `reports/figures/oof_abs_error_by_fold.png`

## OOF summary (pred_loghgb) from temporal CV
- rows: 33560
- MAE: 136.34
- RMSE: 637.30

### By fold
| fold | mae | rmse |
| --- | --- | --- |
| F1 | 114.0488137704163 | 560.5827554888 |
| F2 | 135.16234758450855 | 674.7863964648328 |
| F3 | 140.15797565139457 | 627.5590085176684 |
| F4 | 145.2471671465983 | 644.7361866480006 |

### By equipment
| equipment | mae | count |
| --- | --- | --- |
| Dry Van | 127.17290322888796 | 18996.0 |
| Flatbed | 137.87794927269252 | 6109.0 |
| Reefer | 155.81150150172522 | 8455.0 |

## Validation prediction sanity
- rows: 12000
- min/median/max: 205.55 / 2001.98 / 6598.17
- train rate min/median/max: 57.22 / 2030.76 / 25533.00