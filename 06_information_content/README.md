# 06 — Information content of the factors

| Script | Reproduces |
|---|---|
| `factor_loadings_plot.py` | Figure 7; Appendix Figures B.9, B.10, F.13–F.16 |
| `incremental_correlation.py` | Table 11, Figure 8 |
| `industry_factors.py` | Table 12 |
| `incremental_predictability.py` | Table 13 |
| `standalone_predictors.py` | Appendix Table G.27 |

## Usage

Run from the repository root:

```bash
python 06_information_content/factor_loadings_plot.py
python 06_information_content/incremental_correlation.py
python 06_information_content/industry_factors.py
python 06_information_content/incremental_predictability.py
python 06_information_content/standalone_predictors.py
```

Results are written to `outputs/tables/` and `outputs/figures/`.

Rolling forecasts are supplied in `outputs/predictions/`. Rebuild them with step 1 of the root runner if needed.
