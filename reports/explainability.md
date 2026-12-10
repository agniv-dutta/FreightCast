# Explainability (E7)

Proxy model: first HGB estimator from saved ensemble (when available).

## Global top features (mean |SHAP|)

| rank | feature | mean|SHAP| |
|---:|---|---:|
| 1 | log_distance | 0.5411 |
| 2 | equip_Dry_Van | 0.0288 |
| 3 | log_weight | 0.0166 |
| 4 | quote_signal | 0.0141 |
| 5 | market_index | 0.0138 |
| 6 | equip_Reefer | 0.0091 |
| 7 | distance_haversine_ratio | 0.0011 |
| 8 | day_of_week | 0.0006 |
| 9 | equip_Flatbed | 0.0001 |
| 10 | weight_pct_of_cap | 0.0000 |
| 11 | distance | 0.0000 |
| 12 | distance_sq | 0.0000 |
| 13 | weight | 0.0000 |
| 14 | is_weekend | 0.0000 |

## Top features by equipment (mean |SHAP|, top 5 each)

### Dry Van (n=177)
- log_distance: 0.5204
- equip_Dry_Van: 0.0256
- log_weight: 0.0169
- market_index: 0.0137
- quote_signal: 0.0115

### Flatbed (n=56)
- log_distance: 0.5155
- equip_Dry_Van: 0.0334
- log_weight: 0.0162
- market_index: 0.0138
- quote_signal: 0.0137

### Reefer (n=67)
- log_distance: 0.6169
- equip_Dry_Van: 0.0335
- quote_signal: 0.0211
- equip_Reefer: 0.0180
- log_weight: 0.0163


## Worked examples (up to 8 rows)

### Example 1 (equipment=Reefer)
- log_distance: shap=-0.5283, value=6.1755
- equip_Dry_Van: shap=0.0336, value=0.0000
- log_weight: shap=-0.0278, value=10.0979
- quote_signal: shap=0.0239, value=1.6933
- equip_Reefer: shap=0.0175, value=1.0000

### Example 2 (equipment=Reefer)
- log_distance: shap=0.1930, value=7.0147
- equip_Dry_Van: shap=0.0371, value=0.0000
- market_index: shap=-0.0149, value=0.8001
- log_weight: shap=-0.0130, value=10.1851
- equip_Reefer: shap=0.0110, value=1.0000

### Example 3 (equipment=Reefer)
- log_distance: shap=0.5328, value=7.3811
- equip_Dry_Van: shap=0.0352, value=0.0000
- equip_Reefer: shap=0.0313, value=1.0000
- log_weight: shap=0.0262, value=10.6701
- quote_signal: shap=-0.0052, value=1.9218

### Example 4 (equipment=Dry Van)
- log_distance: shap=-0.3124, value=6.4655
- market_index: shap=-0.0234, value=0.8477
- quote_signal: shap=-0.0219, value=1.9248
- equip_Dry_Van: shap=-0.0212, value=1.0000
- log_weight: shap=-0.0196, value=10.1701

### Example 5 (equipment=Flatbed)
- log_distance: shap=0.7951, value=7.7573
- log_weight: shap=-0.0296, value=10.0058
- equip_Dry_Van: shap=0.0266, value=0.0000
- quote_signal: shap=-0.0219, value=1.7834
- market_index: shap=-0.0139, value=0.9951

### Example 6 (equipment=Dry Van)
- log_distance: shap=0.9763, value=7.9611
- quote_signal: shap=-0.0257, value=1.6460
- log_weight: shap=-0.0240, value=10.1124
- equip_Dry_Van: shap=-0.0220, value=1.0000
- market_index: shap=-0.0167, value=0.9699

### Example 7 (equipment=Dry Van)
- log_distance: shap=0.4887, value=7.3428
- equip_Dry_Van: shap=-0.0267, value=1.0000
- market_index: shap=-0.0187, value=0.9194
- log_weight: shap=0.0183, value=10.4835
- equip_Reefer: shap=-0.0071, value=0.0000

### Example 8 (equipment=Reefer)
- log_distance: shap=0.2729, value=7.1078
- equip_Dry_Van: shap=0.0406, value=0.0000
- equip_Reefer: shap=0.0221, value=1.0000
- log_weight: shap=0.0215, value=10.5696
- quote_signal: shap=0.0018, value=1.8438
