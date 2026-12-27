# Replication Package: The Information Content of Realized Volatility Factors

Replication code and data for

> Ye, W., Yun, Y., & Wu, B. (2026). The Information Content of Realized Volatility Factors.
> *International Journal of Forecasting*.

This package contains the daily inputs, Python scripts, intermediate forecasts and
reference outputs for the main article and supplementary appendices.
Prepared by Yining Yun. Contact Bin Wu, corresponding author, at bin.w@ustc.edu.cn.

## Quick start

Use Python 3.14 and run the following commands from the repository root in a virtual environment.

```bash
python -m pip install -r requirements.txt
python run_all.py --cached
python -m pytest -q tests
```

The cached run recreates the tables and figures from the supplied forecasts.
For a full rebuild from the daily data, run `python run_all.py --jobs 2`.
The rolling forecasts are the most time-consuming step. To use less memory, specify
`--jobs 1`. Logs are in `outputs/logs/`. Use `--list` for the step index and
`--from N --to M` to run a range of steps. A targeted check of the 22-day baseline is

```bash
python 04_out_of_sample/build_predictions.py --spec w5 -H 22 --jobs 1
python 04_out_of_sample/oos_r2.py
```

Table 1 includes centered factor means near machine precision. Their signs and last
digits can depend on the numerical library. The CSV retains full precision for the
Ljung–Box statistics, which are displayed as integers in the article. Table 3 uses
the adjusted R² column (`adj_r2`). In Appendix A, `reject_unit_root` records rejection
of the ADF null at 10%.
The Table 4 row for `w5,22,VF1` should give 3.699% (1,949 forecasts).
See [changes](CHANGELOG.md) for differences from the earlier replication release.

## Computing environment

| | |
|---|---|
| Operating system | Windows 11 (64-bit) |
| Processor | Intel Core i7-1195G7, 2.90 GHz, 4 cores / 8 threads |
| Memory | 16 GB |
| Language | Python 3.14.0 |

All required packages and their exact versions are listed in `requirements.txt`:

| Package | Version |
|---|---|
| numpy | 2.3.5 |
| pandas | 2.3.3 |
| scipy | 1.16.3 |
| scikit-learn | 1.8.0 |
| statsmodels | 0.14.6 |
| arch | 8.0.0 |
| matplotlib | 3.10.7 |
| pytest (tests only) | 9.1.1 |

### Recreating the environment

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

The versions are pinned because other versions of scikit-learn and arch may give slightly different
PCA and MCS results.

## Data

All daily inputs for the replication are included in `data/raw/`. The sample period is 2 January 2004 to 31 December 2016 (3,251 trading days for the stock panel).
All realized volatilities (RV) are annualized. CSV files are plain text; `.csv.gz` files are gzip-compressed CSV.

| File | Content |
|---|---|
| `lasso_data.csv` | Daily RV of 332 S&P 500 constituents, and `RV_1Day`, `RV_5Day`, `RV_22Day` of the S&P 500 index |
| `targets.csv` | Forecast targets: S&P 500 RV over the next 1 / 5 / 22 days |
| `market_rv.csv` | Daily S&P 500 RV (`RV_final`) and its 1 / 5 / 22-day averages |
| `industry_mapping.csv` | Industry of each of the 332 stocks (14 SIC industries) |
| `predictors/vix.csv`, `epu.csv`, `skew.csv` | VIX, Economic Policy Uncertainty index (EPU), SKEW index |
| `decomposition/continuous_rv.csv.gz`, `jump_rv.csv.gz` | Continuous and jump components of the stocks' RV (§6.1) |
| `decomposition/continuous_rv_tau{4,4.5,5.5,6}.csv.gz`, `jump_rv_tau{4,4.5,5.5,6}.csv.gz` | The same components for jump-test thresholds τ = 4, 4.5, 5.5 and 6 (Appendix C); the files without a suffix use τ = 5 |
| `decomposition/good_rv.csv.gz`, `bad_rv.csv.gz` | Upside and downside realized variances of the stocks (§6.2) |
| `decomposition/extreme_neg_rv.csv.gz`, `moderate_neg_rv.csv.gz`, `neutral_rv.csv.gz`, `moderate_pos_rv.csv.gz`, `extreme_pos_rv.csv.gz` | Realized partial variances of the stocks' RV, one file per return category (§6.3) |

### Sources

- **Individual stocks**: high-frequency returns of the 332 constituents are from Pelger (2020),
  publicly available with the article: Pelger, M. (2020). Understanding systematic risk: A
  high-frequency approach. *The Journal of Finance*, 75(4), 2179–2220.
  https://doi.org/10.1111/jofi.12898
- **S&P 500 index**: high-frequency data are from Pi-Trading (https://www.pitrading.com).
- **VIX and SKEW**: Cboe Global Markets. **EPU**: Baker, Bloom & Davis (https://www.policyuncertainty.com).

## Forecast timing and evaluation

Each forecast row is dated at the close of the last observed trading day. At index `t`,
the target covers the next `h` trading days. The last training row is `t-h`, inclusive.
Each estimation window contains 252 completed targets per year. A five-year window gives
1,991, 1,983 and 1,949 forecasts at 1, 5 and 22 days, respectively.

- Estimate PCA and residual-scaled sPCA inside each window. For Table 10, use correlation
  eigenvectors and project the demeaned series without a second standardization.
- Use the last 504 completed errors to estimate DMSPE weights. The model fitting sample
  for the validation block also excludes unobserved targets. Tables 4 and 10 share
  the same five stock-level combination forecasts.
- Split the sVF forecasts from Table 4 by the last observed daily market volatility
  (standard deviation scale, cutoffs 0.075 and 0.115). In Table 5, HAC lags preserve
  trading-day distances. The script checks that HAR-error-weighted group results
  recover the pooled R².
- In Table 6, select BIC and five-fold LASSO subsets inside each completed outer window.
  Refit the selected model by OLS. Report Table 13 gains relative to HAR plus the
  corresponding predictor.
- Use a right-tail Clark–West test with Bartlett HAC weights and h−1 lags.
  For forecast combinations, interpret the adjusted loss comparisons descriptively.
  MCS uses 1,000 bootstrap replicates with seed 42.
- Section 5.1 uses equally weighted industry factors (Finance–VF1 absolute Pearson
  correlation 0.964). Section 5.2 uses industry principal components (Finance individual
  generalized correlation 0.956, rank 6). See `section5_industry_factor_correlations.csv`
  and `table11_note_values.csv`.

## Data preparation

The main pipeline starts from daily inputs. The stock panel and market targets in
`lasso_data.csv` and `targets.csv` are on the standard deviation scale. The loader
takes the log of squared values. Decomposition panels already contain annualized variances.
The 3,273 daily decomposition observations include the initial history needed to construct HAR.
See [data notes](data/README.md) for thresholds and an optional intraday reconstruction.

## Forecast files

Step 1 writes 72 dated CSVs in `outputs/predictions/`. All are included.
The file suffix identifies the horizon. Each file includes the realized target
(`actual`), HAR and model forecasts on the log variance scale.

| Prefix | Application |
|---|---|
| `w5`, `w4`, `w6` | Tables 4, 5, 7–9, Figures 5–6 |
| `w5_h*_corr` | Table 10, combined with stock forecasts from `w5` |
| `multi` | Table 6 |
| `industry` | Tables 12–13 and G.27 |
| `continuous`, `jump`, `bad`, `good` | Tables 14–15 |
| `extreme_neg` through `extreme_pos` | Table 16, one panel per return interval |
| `continuous_*`, `jump_*` | Appendix C at alternative thresholds, and Appendix D for `continuous_5` using log(CC) |

Forecast evaluation CSVs in `outputs/tables/` identify the specification and benchmark.
The `oos_r2` column there is in percent except for `figure5_yearly_r2.csv` (fractions).
`mspe_adj` is the adjusted mean loss differential, `cw_stat` its test statistic
and `cw_pvalue` the upper-tail probability. Table 16 reports the statistic.
`VF` and `sVF` refer to the component named in the `spec` column for Tables 14–16.
The six Figure 5 PNG panels follow the order PCA, sPCA by horizon. Figure 6 is
`figure6_svf.png`. Table numbering follows the authors' corrected proof.

For numerical checks, the tests compare selected forecasts reconstructed from the
daily inputs with the bundled files and check that future outcomes cannot enter DMSPE
validation. The 22-day Table 6 VF1 + VF3 result is 4.1148108% before rounding.

## Script index

| Step | Paper output | Script |
|---|---|---|
| 1 | All rolling forecasts, 24 specifications × 3 horizons | `04_out_of_sample/build_predictions.py` |
| 2 | Table 1 | `02_data_description/basic_statistics.py` |
| 3 | Table 2 | `02_data_description/long_memory_test.py` |
| 4 | Figure 1 | `02_data_description/acf_pacf_plot.py` |
| 5 | Figure 2 | `02_data_description/factor_timeseries_plot.py` |
| 6 | Tables A.17, A.18 | `02_data_description/adf_test.py` |
| 7 | Figure 4 | `01_factor_construction/eigenvalue_ratio.py` |
| 8 | Figure H.17 | `01_factor_construction/eigenvalue_ratio.py --gamma 0.30` |
| 9 | Table 3 | `03_in_sample_results/in_sample_regression.py` |
| 10 | Tables 4, 9 | `04_out_of_sample/oos_r2.py` |
| 11 | Table 5, Figure 6 | `04_out_of_sample/regime_analysis.py` |
| 12 | Table 6 | `04_out_of_sample/multi_factor_combinations.py` |
| 13 | Figure 5 | `04_out_of_sample/time_variation_r2.py` |
| 14 | Tables 7, 8 | `05_robustness/mcs_test.py` |
| 15 | Table 10 | `05_robustness/correlation_matrix_factors.py` |
| 16 | Table 11, Figure 8 | `06_information_content/incremental_correlation.py` |
| 17 | Table 12 | `06_information_content/industry_factors.py` |
| 18 | Table 13 | `06_information_content/incremental_predictability.py` |
| 19 | Figure 7; Figures B.9, B.10, F.13–F.16 | `06_information_content/factor_loadings_plot.py` |
| 20 | Table G.27 | `06_information_content/standalone_predictors.py` |
| 21 | Tables 14, 15 | `07_extensions/component_factors.py` |
| 22 | Table 16 | `07_extensions/partial_variance_factors.py` |
| 23 | Figure 3 | `02_data_description/sector_composition_plot.py` |
| 24 | Figures E.11, E.12 | `07_extensions/component_factor_counts.py` |
| 25 | Tables C.19–C.22, D.23 | `07_extensions/component_robustness.py` |
| 26 | Tables F.24–F.26 | `07_extensions/component_summary_statistics.py` |

## Licence

- **Code**: [MIT License](LICENSE).
- **Data**: provided solely for replicating the results of this paper. Users of the individual stock data
  should cite Pelger (2020); the S&P 500 high-frequency data are from Pi-Trading.

## Citation

> Ye, W., Yun, Y., & Wu, B. (2026). The Information Content of Realized Volatility Factors.
> *International Journal of Forecasting*.
