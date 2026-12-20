Live paper trading, 06 Jul 2026 to 31 Oct 2026 (5,089 traded half-hours, about 106 days). Perfect foresight over the same intervals: $676.

| Strategy | Net profit | $/kW/year | % of perfect foresight | Sharpe (daily, ann.) | Max drawdown | Full cycles |
|---|---|---|---|---|---|---|
| RL agent, deployed seed (3) | $120 | $8 | 18% | 7.35 | $22 | 55 |
| RL agent, all 5 seeds (mean ± std) | $120 ± 37 | $8 | 18% | 7.45 | $15 | 47 |
| Threshold rule (baseline) | $149 | $10 | 22% | 7.42 | $5 | 43 |

Price forecast, 30 minutes ahead (5,089 intervals):

| Measure | Model | Naive baseline |
|---|---|---|
| Prices inside the 90% range | 89.2% | target 90% |
| Median width of the 90% range | $35/MWh | |
| Pinball loss (avg of q05, q50, q95) | $3.06/MWh | $4.04/MWh (+24% skill) |
| Mean absolute error of the median | $10.49/MWh | $11.25/MWh last price (+7% skill) |
