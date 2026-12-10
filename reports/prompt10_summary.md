# Prompt 10 artifacts (saved)

- OOF pred column used: `pred_loghgb`
- Rows: 33560

## Files
- `prompt10_oof_by_equipment.csv`
- `prompt10_oof_by_distance_bin.csv`
- `prompt10_oof_by_fold.csv`
- `prompt10_worst50_oof_errors.csv`

## Top equipment by MAE (top 10)

equipment     n        mae     mape       rmse
   Reefer  8455 155.184578 6.269934 651.479721
  Flatbed  6109 138.816522 5.868023 549.706734
  Dry Van 18996 125.169619 5.453654 656.130805

## By distance bin

 dist_bin     n        mae     mape
    >2000  5318 249.176124 5.630494
1000-2000 10475 178.249053 5.390946
 500-1000 10510  95.546582 5.899228
  250-500  5335  53.000420 5.950563
    <=250  1922  30.493516 6.398229

## By fold

fold    n        mae     mape
  F1 4913 115.378395 5.583442
  F2 9695 133.639781 5.143463
  F3 9429 139.110262 6.118020
  F4 9523 143.198092 6.035233