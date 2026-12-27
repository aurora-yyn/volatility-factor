"""Table 12 and Section 5.1. Equally weighted log variance industry factors."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table
import pandas as pd
from volfactor.factors import extract_pca
from volfactor.io import load_industry_map, load_panel, stock_columns
from volfactor.panels import INDUSTRY_LABELS
from volfactor.paths import TABLES_DIR


def industry_groups(columns: list[str]) -> dict[str, list[str]]:
    """Industry -> the stock columns of that industry in the panel."""
    mapping = load_industry_map()
    present = set(columns)

    groups = {}
    for industry in INDUSTRY_LABELS:
        tickers = mapping.loc[mapping["industry"] == industry, "ticker"]
        cols = [t for t in tickers if t in present]
        if cols:
            groups[industry] = cols
    return groups


#: (industry, volatility factor) pairs whose correlation is reported in §5.1
CORRELATION_PAIRS = [("Finance", "VF1"), ("Oil and gas", "VF3")]


def factor_correlations() -> pd.DataFrame:
    """Pearson correlation between the finance / oil industry factors and VF1 / VF3 (§5.1 text).

    Uses the full 2004–2016 sample and the full-sample PCA factors, the same factors as Figure 7.
    """
    X, _ = load_panel(horizon=1)
    stocks = stock_columns(X)
    vf, _ = extract_pca(X[stocks], X[stocks], n_factors=4)
    groups = industry_groups(stocks)

    rows = []
    print("\n=== Correlation between industry factors and volatility factors (2004–2016) ===")
    for industry, factor in CORRELATION_PAIRS:
        corr = abs(X[groups[industry]].mean(axis=1).corr(vf[factor]))
        rows.append({"industry": INDUSTRY_LABELS[industry], "factor": factor, "abs_corr": corr})
        print(f"    {INDUSTRY_LABELS[industry]:<8s} industry factor vs {factor}: {corr:.3f}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    write_table('table12_industry_factors', ['industry'], list(INDUSTRY_LABELS.values()))
    factor_correlations().to_csv(TABLES_DIR/'section5_industry_factor_correlations.csv', index=False)
