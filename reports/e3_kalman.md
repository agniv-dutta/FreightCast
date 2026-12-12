# E3: Kalman-like smoothing (EMA proxy)

Applied EMA smoothing (alpha=0.4) to monthly mean `market_index` as a lightweight proxy experiment.

**Note (clarified):** This is **not** a true Kalman filter implementation (no state-space model / covariance updates). It is a documented EMA proxy retained for reproducibility; a full Kalman approach would require installing/configuring a library and a defined state model (out of scope for this pass).

Artifacts: `reports/e3_market_index_smoothed.csv`, `reports/e3_kalman_summary.json`.
