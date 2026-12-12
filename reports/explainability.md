# Explainability (E7) — expanded pack

Proxy model: first HGB estimator from saved ensemble (when available).

## Global top features (mean |SHAP|)

| rank | feature | mean|SHAP| |
|---:|---|---:|
| 1 | log_distance | 0.5417 |
| 2 | equip_Dry_Van | 0.0291 |
| 3 | log_weight | 0.0176 |
| 4 | market_index | 0.0152 |
| 5 | quote_signal | 0.0142 |
| 6 | equip_Reefer | 0.0095 |
| 7 | distance_haversine_ratio | 0.0015 |
| 8 | day_of_week | 0.0014 |
| 9 | equip_Flatbed | 0.0001 |
| 10 | weight_pct_of_cap | 0.0000 |
| 11 | distance | 0.0000 |
| 12 | distance_sq | 0.0000 |
| 13 | weight | 0.0000 |
| 14 | is_weekend | 0.0000 |

## Top features by equipment (mean |SHAP|, top 5 each)

### Dry Van (n=177)
- log_distance: 0.5209
- equip_Dry_Van: 0.0260
- log_weight: 0.0178
- market_index: 0.0148
- quote_signal: 0.0120

### Flatbed (n=56)
- log_distance: 0.5162
- equip_Dry_Van: 0.0336
- log_weight: 0.0167
- market_index: 0.0156
- quote_signal: 0.0129

### Reefer (n=67)
- log_distance: 0.6181
- equip_Dry_Van: 0.0337
- quote_signal: 0.0211
- equip_Reefer: 0.0190
- log_weight: 0.0176


## Worked examples (up to 8 rows)

### Example 1 (equipment=Reefer)
- log_distance: shap=-0.5207, value=6.1755
- equip_Dry_Van: shap=0.0303, value=0.0000
- log_weight: shap=-0.0274, value=10.0979
- equip_Reefer: shap=0.0211, value=1.0000
- quote_signal: shap=0.0210, value=1.6933

### Example 2 (equipment=Reefer)
- log_distance: shap=0.1962, value=7.0147
- equip_Dry_Van: shap=0.0372, value=0.0000
- market_index: shap=-0.0179, value=0.8001
- equip_Reefer: shap=0.0156, value=1.0000
- log_weight: shap=-0.0124, value=10.1851

### Example 3 (equipment=Reefer)
- log_distance: shap=0.5306, value=7.3811
- equip_Dry_Van: shap=0.0370, value=0.0000
- log_weight: shap=0.0283, value=10.6701
- equip_Reefer: shap=0.0270, value=1.0000
- quote_signal: shap=-0.0088, value=1.9218

### Example 4 (equipment=Dry Van)
- log_distance: shap=-0.3091, value=6.4655
- equip_Dry_Van: shap=-0.0237, value=1.0000
- log_weight: shap=-0.0201, value=10.1701
- market_index: shap=-0.0193, value=0.8477
- quote_signal: shap=-0.0188, value=1.9248

### Example 5 (equipment=Flatbed)
- log_distance: shap=0.7941, value=7.7573
- log_weight: shap=-0.0310, value=10.0058
- equip_Dry_Van: shap=0.0292, value=0.0000
- quote_signal: shap=-0.0209, value=1.7834
- market_index: shap=-0.0148, value=0.9951

### Example 6 (equipment=Dry Van)
- log_distance: shap=0.9829, value=7.9611
- log_weight: shap=-0.0302, value=10.1124
- quote_signal: shap=-0.0286, value=1.6460
- market_index: shap=-0.0223, value=0.9699
- equip_Dry_Van: shap=-0.0200, value=1.0000

### Example 7 (equipment=Dry Van)
- log_distance: shap=0.4899, value=7.3428
- equip_Dry_Van: shap=-0.0256, value=1.0000
- log_weight: shap=0.0196, value=10.4835
- market_index: shap=-0.0196, value=0.9194
- equip_Reefer: shap=-0.0085, value=0.0000

### Example 8 (equipment=Reefer)
- log_distance: shap=0.2711, value=7.1078
- equip_Dry_Van: shap=0.0439, value=0.0000
- log_weight: shap=0.0224, value=10.5696
- equip_Reefer: shap=0.0153, value=1.0000
- quote_signal: shap=-0.0024, value=1.8438


## Notes (PDP/ICE proxies)

- See `reports/figures/e7_pdp_log_distance.png` and `reports/figures/e7_ice_log_distance.png` for log_distance proxies.
- SHAP global bar: `reports/figures/e7_shap_global_top20.png` (if generated).