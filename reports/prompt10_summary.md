# Prompt 10 artifacts (saved)

- OOF pred column used: `pred_blend_best_biascorr`
- Rows: 33560

## Files
- `prompt10_oof_by_equipment.csv`
- `prompt10_oof_by_distance_bin.csv`
- `prompt10_oof_by_fold.csv`
- `prompt10_worst50_oof_errors.csv`

## Top equipment by MAE (top 10)

equipment     n        mae     mape       rmse
   Reefer  8455 136.047063 6.758720 640.257051
  Flatbed  6109 135.877736 7.397110 540.787497
  Dry Van 18996 133.020390 7.481927 651.498451

## By distance bin

 dist_bin     n        mae      mape
    >2000  5318 207.079526  4.840494
1000-2000 10475 159.322660  4.925364
 500-1000 10510 101.459917  6.636841
  250-500  5335  93.490813 10.877296
    <=250  1922  89.458557 20.469361

## By fold

fold    n        mae     mape
  F1 4913 138.309330 8.368504
  F2 9695 142.477167 7.279168
  F3 9429 130.792064 7.018629
  F4 9523 127.390748 6.993172