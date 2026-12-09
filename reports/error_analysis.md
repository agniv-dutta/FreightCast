# Error Analysis

## Plots (saved)
- `reports/figures/oof_residuals_vs_pred.png`
- `reports/figures/oof_abs_error_by_equipment.png`
- `reports/figures/oof_abs_error_by_fold.png`

## OOF summary (pred_loghgb) from temporal CV
- rows: 33560
- MAE: 135.22
- RMSE: 636.88

### By fold
| fold | mae | rmse |
| --- | --- | --- |
| F1 | 115.37839513135202 | 560.442515591233 |
| F2 | 133.6397811010417 | 674.2802361957158 |
| F3 | 139.1102616350554 | 626.7112089091529 |
| F4 | 143.19809232927417 | 644.6921000726227 |

### By equipment
| equipment | mae | count |
| --- | --- | --- |
| Dry Van | 125.16961935237218 | 18996.0 |
| Flatbed | 138.8165216295659 | 6109.0 |
| Reefer | 155.18457757668452 | 8455.0 |

## Validation prediction sanity
- rows: 12000
- min/median/max: 214.98 / 2006.95 / 6404.86
- train rate min/median/max: 57.22 / 2030.76 / 25533.00