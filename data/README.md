# Data

Sample period: 2 January 2004 to 31 December 2016. All realized volatilities (RV) are annualized.

| File | Content |
|---|---|
| `raw/lasso_data.csv` | Daily RV of 332 S&P 500 constituents, and `RV_1Day`, `RV_5Day`, `RV_22Day` of the S&P 500 index |
| `raw/targets.csv` | Forecast targets: S&P 500 RV over the next 1 / 5 / 22 days |
| `raw/market_rv.csv` | Daily S&P 500 RV (`RV_final`) and its 1 / 5 / 22-day averages |
| `raw/industry_mapping.csv` | Industry of each of the 332 stocks (14 SIC industries) |
| `raw/predictors/vix.csv`, `epu.csv`, `skew.csv` | VIX, Economic Policy Uncertainty index (EPU), SKEW index |
| `raw/decomposition/continuous_rv.csv.gz`, `jump_rv.csv.gz` | Continuous and jump components of the 332 stocks' RV (§6.1) |
| `raw/decomposition/continuous_rv_tau{4,4.5,5.5,6}.csv.gz`, `jump_rv_tau{4,4.5,5.5,6}.csv.gz` | The same components for jump-test thresholds τ = 4, 4.5, 5.5 and 6 (Appendix C); the files without a suffix use τ = 5 |
| `raw/decomposition/good_rv.csv.gz`, `bad_rv.csv.gz` | Upside and downside realized variances of the 332 stocks (§6.2) |
| `raw/decomposition/extreme_neg_rv.csv.gz`, `moderate_neg_rv.csv.gz`, `neutral_rv.csv.gz`, `moderate_pos_rv.csv.gz`, `extreme_pos_rv.csv.gz` | Realized partial variances of the 332 stocks, one file per return category (§6.3) |

## Sources

- High-frequency returns of the individual stocks are from Pelger (2020):
  Pelger, M. (2020). Understanding systematic risk: A high-frequency approach.
  *The Journal of Finance*, 75(4), 2179–2220. https://doi.org/10.1111/jofi.12898
- High-frequency data of the S&P 500 index are from Pi-Trading.
- VIX and SKEW are from CBOE; EPU is from Baker, Bloom & Davis (https://www.policyuncertainty.com).

Daily RV is computed from 5-minute returns between 9:35 and 16:00, giving 77 returns per day.

If you use these data, please cite this paper and Pelger (2020).


## Initial period and partial variances

The initial period ends on 3 February 2009. For each stock use the 10th, 40th,
60th and 90th percentiles of the intraday returns through that date, including the
history needed for HAR. The boundaries are in `raw/decomposition/initial_quantiles.csv`.
Treat absolute returns below 1e-8 as zero. Assign exact ties to the higher interval.
Sum squared returns by date and interval and multiply by 252. Keep the raw daily zeros
in the files so the five panels sum to total variance. Before taking logs, use each
stock's smallest positive initial-period value for zeros. The neutral panel has 311
eligible stocks, the other four have 332. Appendix D also uses initial-period minima
for the log of continuous variation.

The package includes daily panels. Optionally, with a local CSV of the original
five-minute decimal returns (sorted `Datetime` column and the 332 stock columns,
same ticker order as the daily files), run

```bash
python preprocessing/partial_variances.py path/to/returns.csv scratch/partial
```

This optional reconstruction is independent of the main replication. Use a separate
destination when comparing the output with the distributed data.
