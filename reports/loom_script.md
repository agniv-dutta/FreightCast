# Loom Script (2:30), camera on

0:00–0:15 — Intro and goal
- "Hi, I built a reproducible freight rate prediction pipeline. Goal: predict posted rates for 12k future loads (Nov–Dec 2025) and produce the fixed December chart."

0:15–0:50 — Key findings
- "Distance is dominant; rate roughly scales with distance. Equipment matters: Reefer/Flatbed premiums vs Dry Van. Market regime (market_index) moves over time; validation is future, so we must respect time."

0:50–1:20 — Data quality and fixes
- "I found negative weights (fixed by abs + flag), missing weights (imputed by equipment median learned on train), missing market_index (imputed from same-date medians), and some distance anomalies flagged. There are 8 unseen cities in validation, so I use geometry-first features and safe fallbacks."

1:20–1:50 — Validation approach
- "I use forward-chaining temporal CV (train earlier, validate later) with gaps, not random K-Fold, because this is forecasting. I also consider cold-city holdouts to mimic unseen cities and report MAE/RMSE/MAPE/R2."

1:50–2:15 — Model and results
- "Baseline shows simple RPM baselines and a Ridge-on-log model improve over global medians. The planned approach is linear backbone + GBM residuals + blending on log(rate) with bias correction; current repo includes a baseline pipeline and scaffold for the full stack."

2:15–2:45 — Code walkthrough
- "Quick tour: `cleaning.py` does fit-on-train transforms, `features.py` builds leakage-aware features, `validation.py` defines temporal folds, then `train/predict/december` run the pipeline and `score.py` validates outputs and generates the chart."

## Likely follow-ups (answers)
1. Why not random split? Because validation is future time; random split leaks information.
2. How handle unseen cities? Geometry features first, shrunk/fallback stats (lane→region→global), and cold-city CV checks.
3. Biggest risk in December? No December in training history; regime/seasonality extrapolation depends on available signals (market_index from validation window context) — limitations stated clearly.
4. Why log target? Heavy tail and relative error focus; invert with care (bias correction considered).
5. How to reproduce? `pip install -r requirements.txt`, place data in `data/raw/`, run `python -m freight_rate.train` then `predict` then `december` then `score.py`.
