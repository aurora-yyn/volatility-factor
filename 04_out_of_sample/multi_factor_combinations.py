"""Table 6. VF1, all subsets with at least two factors, BIC and LASSO."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table
from volfactor.forecast import MULTI


if __name__ == "__main__":
    write_table('table6_multi_factor_combinations', ['multi'], ['VF1'] + MULTI[5:])
