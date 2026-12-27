"""Table 14 / Table 15. Continuous, jump, downside and upside components."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table
from volfactor.forecast import FACTORS
from volfactor.panels import COMPONENTS


if __name__ == "__main__":
    write_table('table14_table15_components', COMPONENTS, FACTORS)
