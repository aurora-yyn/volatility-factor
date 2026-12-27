# 07 — Extensions

| Script | Reproduces |
|---|---|
| `component_factors.py` | Tables 14, 15 |
| `partial_variance_factors.py` | Table 16 |
| `component_robustness.py` | Appendix Tables C.19–C.22, D.23 |
| `component_factor_counts.py` | Appendix Figures E.11, E.12 |
| `component_summary_statistics.py` | Appendix Tables F.24–F.26 |

## Usage

Run from the repository root:

```bash
python 07_extensions/component_factors.py
python 07_extensions/partial_variance_factors.py
python 07_extensions/component_robustness.py
python 07_extensions/component_factor_counts.py
python 07_extensions/component_summary_statistics.py
```

Rolling forecasts are supplied in `outputs/predictions/`. Rebuild them with step 1 of the root runner if needed.
