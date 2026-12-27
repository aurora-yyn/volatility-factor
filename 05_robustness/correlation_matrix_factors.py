"""Table 10. Correlation loadings and common combination forecasts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table
from volfactor.forecast import FACTORS, COMBINATIONS


if __name__ == "__main__":
    write_table('table10_correlation_matrix', ['corr'], FACTORS + COMBINATIONS)
