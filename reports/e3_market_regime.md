# E3: Market regime / nowcasting (extended scaffold)

Monthly `market_index` stats with rolling mean and month-to-month deltas from train.

## Summary

```json
{
  "n_months": 10,
  "overall_mean_market_index": 1.0833867156595136,
  "overall_std_market_index": 0.1680909157944615,
  "largest_monthly_mean_jump": 0.13476938224467427,
  "largest_monthly_mean_drop": -0.2194124526687582,
  "note": "Extended monthly stats + rolling mean + deltas (still no Kalman; scaffold+)."
}
```

Artifacts: `reports/e3_monthly_market_index_stats.csv`, `reports/e3_market_regime_summary.json`.