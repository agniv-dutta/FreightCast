# Explainability (E7)

## Global top features (mean |SHAP|, proxy model)

| rank | feature | mean|SHAP| |
|---:|---|---:|
| 1 | log_distance | 0.5405 |
| 2 | equip_Dry_Van | 0.0287 |
| 3 | log_weight | 0.0169 |
| 4 | quote_signal | 0.0145 |
| 5 | market_index | 0.0135 |
| 6 | equip_Reefer | 0.0092 |
| 7 | distance_haversine_ratio | 0.0010 |
| 8 | day_of_week | 0.0006 |
| 9 | equip_Flatbed | 0.0001 |
| 10 | weight_pct_of_cap | 0.0000 |
| 11 | distance | 0.0000 |
| 12 | distance_sq | 0.0000 |
| 13 | weight | 0.0000 |
| 14 | is_weekend | 0.0000 |

## Worked examples (5 random train rows, proxy SHAP top contributors)

### Example 1
- log_distance: shap=-0.5283, value=6.1755
- equip_Dry_Van: shap=0.0336, value=0.0000
- log_weight: shap=-0.0278, value=10.0979
- quote_signal: shap=0.0239, value=1.6933
- equip_Reefer: shap=0.0175, value=1.0000

### Example 2
- log_distance: shap=0.1930, value=7.0147
- equip_Dry_Van: shap=0.0371, value=0.0000
- market_index: shap=-0.0149, value=0.8001
- log_weight: shap=-0.0130, value=10.1851
- equip_Reefer: shap=0.0110, value=1.0000

### Example 3
- log_distance: shap=0.5328, value=7.3811
- equip_Dry_Van: shap=0.0352, value=0.0000
- equip_Reefer: shap=0.0313, value=1.0000
- log_weight: shap=0.0262, value=10.6701
- quote_signal: shap=-0.0052, value=1.9218

### Example 4
- log_distance: shap=-0.3124, value=6.4655
- market_index: shap=-0.0234, value=0.8477
- quote_signal: shap=-0.0219, value=1.9248
- equip_Dry_Van: shap=-0.0212, value=1.0000
- log_weight: shap=-0.0196, value=10.1701

### Example 5
- log_distance: shap=0.7951, value=7.7573
- log_weight: shap=-0.0296, value=10.0058
- equip_Dry_Van: shap=0.0266, value=0.0000
- quote_signal: shap=-0.0219, value=1.7834
- market_index: shap=-0.0139, value=0.9951
