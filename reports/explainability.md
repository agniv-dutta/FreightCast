# Explainability (E7)

The lane time series and residuals use held-out OOF predictions joined by load ID. SHAP panels explain the saved HGB model.

## Global SHAP importance

| Feature | Mean absolute SHAP |
|---|---:|
| log_distance | 0.54550 |
| equip_Dry_Van | 0.02927 |
| log_weight | 0.01748 |
| market_index | 0.01422 |
| quote_signal | 0.01377 |
| equip_Reefer | 0.00982 |
| day_of_week | 0.00128 |
| distance_haversine_ratio | 0.00127 |
| equip_Flatbed | 0.00012 |
| weight_pct_of_cap | 0.00000 |
| distance | 0.00000 |
| distance_sq | 0.00000 |
| weight | 0.00000 |
| is_weekend | 0.00000 |

## Lane deep dives

### phoenix -> shreveport (full-train rows: 39, OOF rows: 22)
### columbia -> oklahoma city (full-train rows: 39, OOF rows: 23)
### lexington -> atlanta (full-train rows: 39, OOF rows: 24)
### fort wayne -> philadelphia (full-train rows: 38, OOF rows: 22)
### richmond -> oklahoma city (full-train rows: 37, OOF rows: 23)
### fort wayne -> hartford (full-train rows: 37, OOF rows: 24)
### richmond -> phoenix (full-train rows: 37, OOF rows: 16)
### lexington -> cincinnati (full-train rows: 37, OOF rows: 24)
### shreveport -> hartford (full-train rows: 37, OOF rows: 19)
### lexington -> kansas city (full-train rows: 37, OOF rows: 26)
### lexington -> fort wayne (full-train rows: 32, OOF rows: 15)

## PDP, ICE bands, and interactions

PDP curves show mean prediction; shaded bands show the 10th–90th percentile of row level ICE curves.

## 10 worked price narratives

**Example 1 (Dry Van, dist=274, weight=30658, mi=0.96, date=2025-01-01)** predicted≈$631.54. Key drivers: log_distance (SHAP -1.07, value 5.62); equip_Dry_Van (SHAP -0.02, value 1); market_index (SHAP -0.01, value 0.957).
**Example 2 (Dry Van, dist=2067, weight=36018, mi=0.91, date=2025-02-03)** predicted≈$3727.22. Key drivers: log_distance (SHAP +0.71, value 7.63); equip_Dry_Van (SHAP -0.03, value 1); quote_signal (SHAP -0.02, value 1.83).
**Example 3 (Reefer, dist=779, weight=19173, mi=0.99, date=2025-03-09)** predicted≈$1743.97. Key drivers: log_distance (SHAP -0.13, value 6.66); log_weight (SHAP -0.03, value 9.86); equip_Dry_Van (SHAP +0.03, value 0).
**Example 4 (Flatbed, dist=1081, weight=33616, mi=1.18, date=2025-04-11)** predicted≈$2404.35. Key drivers: log_distance (SHAP +0.17, value 6.99); equip_Dry_Van (SHAP +0.04, value 0); quote_signal (SHAP -0.01, value 2.02).
**Example 5 (Dry Van, dist=2054, weight=31122, mi=1.37, date=2025-05-15)** predicted≈$3937.05. Key drivers: log_distance (SHAP +0.73, value 7.63); equip_Dry_Van (SHAP -0.03, value 1); market_index (SHAP +0.02, value 1.37).
**Example 6 (Dry Van, dist=1602, weight=33311, mi=1.30, date=2025-06-17)** predicted≈$3244.85. Key drivers: log_distance (SHAP +0.52, value 7.38); equip_Dry_Van (SHAP -0.03, value 1); market_index (SHAP +0.02, value 1.3).
**Example 7 (Flatbed, dist=771, weight=29191, mi=1.09, date=2025-07-21)** predicted≈$1678.00. Key drivers: log_distance (SHAP -0.15, value 6.65); equip_Dry_Van (SHAP +0.03, value 0); log_weight (SHAP -0.01, value 10.3).
**Example 8 (Reefer, dist=1054, weight=39878, mi=0.83, date=2025-08-24)** predicted≈$2333.82. Key drivers: log_distance (SHAP +0.14, value 6.96); equip_Dry_Van (SHAP +0.04, value 0); log_weight (SHAP +0.02, value 10.6).
**Example 9 (Dry Van, dist=1115, weight=30657, mi=0.82, date=2025-09-27)** predicted≈$2179.76. Key drivers: log_distance (SHAP +0.18, value 7.02); equip_Dry_Van (SHAP -0.03, value 1); market_index (SHAP -0.02, value 0.822).
**Example 10 (Dry Van, dist=2860, weight=28359, mi=1.07, date=2025-10-31)** predicted≈$5169.93. Key drivers: log_distance (SHAP +1.02, value 7.96); equip_Dry_Van (SHAP -0.02, value 1); equip_Reefer (SHAP -0.01, value 0).
