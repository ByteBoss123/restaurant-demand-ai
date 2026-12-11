# Tableau dashboard: Restaurant Demand

Data sources (Text file connector, or the Fabric `gold_*` tables through the SQL analytics endpoint):

| File | Grain |
|---|---|
| `backtest_daily.csv` | restaurant x day, Mar 15 - Apr 22 2017: actual, forecasts, 80% range, baseline |
| `forecast_next_39_days.csv` | restaurant x day, Apr 23 - May 31 2017: forecast and range |
| `monitor_accuracy_weekly.csv` | week: model vs baseline RMSLE, range coverage, alert status |
| `monitor_drift.csv` | feature: PSI and status |
| `backtest_by_genre.csv` | genre: model vs baseline RMSLE |

## Calculated fields (on backtest_daily)

```
WAPE model     = SUM([abs_error_model]) / SUM([actual_visitors])
WAPE baseline  = SUM([abs_error_baseline]) / SUM([actual_visitors])
Range coverage = AVG([in_80_range])
Total bias     = (SUM([forecast_expected]) - SUM([actual_visitors])) / SUM([actual_visitors])
```

## Sheets

1. **KPI row**: WAPE model, WAPE baseline, Range coverage, Total bias (four BANs).
2. **Actual vs forecast**: line chart, `visit_date` (day) on Columns, `actual_visitors` and
   `forecast_expected` on Rows (dual axis, synchronized), `forecast_low_80` / `forecast_high_80`
   as a reference band. Filter: `air_store_id` (single value dropdown).
3. **Accuracy by genre**: bars from `backtest_by_genre.csv`, `rmsle_lgbm` vs `rmsle_dow_baseline`.
4. **Accuracy by weeks ahead**: `horizon_week` on Columns, WAPE model vs baseline.
5. **Next 39 days**: from `forecast_next_39_days.csv`, `visit_date` on Columns, `forecast_expected`
   with the low/high band, same store filter (use a parameter shared across both sources).
6. **Monitoring**: `monitor_accuracy_weekly` table colored by `status`; `monitor_drift` bars
   colored by `status` (alert / expected / ok).

Dashboard layout: KPI row on top, sheets 2 and 5 side by side, then 3, 4 and 6 along the bottom.
