"""Table 16. Each partial variance uses a separate cross-sectional panel."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table
from volfactor.forecast import FACTORS
from volfactor.panels import PARTIAL


if __name__ == "__main__":
    write_table('table16_partial_variances', PARTIAL, FACTORS)
