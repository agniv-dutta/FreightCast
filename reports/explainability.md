# Explainability (E7) — full pack (generated)

Proxy model: first HGB estimator from saved ensemble (when available).

## Sanity assertions

- Passed recorded checks (Reefer mean >= Dry Van mean on train sample context; distance trend heuristic).

## Global top features (mean |SHAP|, top 30)

| rank | feature | mean|SHAP| |
|---:|---|---:|
| 1 | log_distance | 0.5377 |
| 2 | equip_Dry_Van | 0.0295 |
| 3 | log_weight | 0.0177 |
| 4 | market_index | 0.0147 |
| 5 | quote_signal | 0.0146 |
| 6 | equip_Reefer | 0.0097 |
| 7 | distance_haversine_ratio | 0.0014 |
| 8 | day_of_week | 0.0013 |
| 9 | equip_Flatbed | 0.0001 |
| 10 | weight_pct_of_cap | 0.0000 |
| 11 | distance | 0.0000 |
| 12 | distance_sq | 0.0000 |
| 13 | weight | 0.0000 |
| 14 | is_weekend | 0.0000 |

## PDP/ICE bands and interaction figures

- See `reports/figures/e7_pdp_band_*.png`, `e7_interaction_*.png`, lane timeseries/resid PNGs.

## Per-lane deep dives (top volume lanes + Lexington→Fort Wayne)

### Lane: phoenix -> baton rouge (n=5)
- Mean actual: 3257.56, mean pred: 3244.12, mean |resid|: 93.15
- Date 2025-01-31: top SHAP drivers: log_distance(-0.521), equip_Dry_Van(+0.030), log_weight(-0.027), equip_Reefer(+0.021), quote_signal(+0.021)
- Date 2025-06-20: top SHAP drivers: log_distance(+0.531), equip_Dry_Van(+0.037), log_weight(+0.028), equip_Reefer(+0.027), quote_signal(-0.009)
- Date 2025-10-07: top SHAP drivers: log_distance(+0.794), log_weight(-0.031), equip_Dry_Van(+0.029), quote_signal(-0.021), market_index(-0.015)


## 10 worked “why this price” narratives (from real SHAP)

**Example 1 (Reefer, dist=480, weight=24292, mi=0.99)** predicted≈$1194.85. Key drivers: log_distance (SHAP -0.52, value 6.18); equip_Dry_Van (SHAP +0.03, value 0); log_weight (SHAP -0.03, value 10.1).
**Example 2 (Reefer, dist=1112, weight=26504, mi=0.80)** predicted≈$2397.75. Key drivers: log_distance (SHAP +0.20, value 7.01); equip_Dry_Van (SHAP +0.04, value 0); market_index (SHAP -0.02, value 0.8).
**Example 3 (Reefer, dist=1604, weight=43049, mi=1.04)** predicted≈$3559.50. Key drivers: log_distance (SHAP +0.53, value 7.38); equip_Dry_Van (SHAP +0.04, value 0); log_weight (SHAP +0.03, value 10.7).
**Example 4 (Dry Van, dist=642, weight=26110, mi=0.85)** predicted≈$1303.84. Key drivers: log_distance (SHAP -0.31, value 6.47); equip_Dry_Van (SHAP -0.02, value 1); log_weight (SHAP -0.02, value 10.2).
**Example 5 (Flatbed, dist=2338, weight=22153, mi=1.00)** predicted≈$4107.63. Key drivers: log_distance (SHAP +0.79, value 7.76); log_weight (SHAP -0.03, value 10); equip_Dry_Van (SHAP +0.03, value 0).
**Example 6 (Dry Van, dist=2866, weight=24646, mi=0.97)** predicted≈$4692.68. Key drivers: log_distance (SHAP +0.98, value 7.96); log_weight (SHAP -0.03, value 10.1); quote_signal (SHAP -0.03, value 1.65).
**Example 7 (Dry Van, dist=1544, weight=35721, mi=0.92)** predicted≈$3061.06. Key drivers: log_distance (SHAP +0.49, value 7.34); equip_Dry_Van (SHAP -0.03, value 1); log_weight (SHAP +0.02, value 10.5).
**Example 8 (Reefer, dist=1220, weight=38931, mi=1.15)** predicted≈$2766.46. Key drivers: log_distance (SHAP +0.27, value 7.11); equip_Dry_Van (SHAP +0.04, value 0); log_weight (SHAP +0.02, value 10.6).
**Example 9 (Reefer, dist=136, weight=29093, mi=1.07)** predicted≈$380.18. Key drivers: log_distance (SHAP -1.69, value 4.92); quote_signal (SHAP +0.04, value 2.87); equip_Dry_Van (SHAP +0.03, value 0).
**Example 10 (Dry Van, dist=2168, weight=15750, mi=1.17)** predicted≈$3965.25. Key drivers: log_distance (SHAP +0.78, value 7.68); log_weight (SHAP -0.03, value 9.66); equip_Dry_Van (SHAP -0.02, value 1).