"""Table 4 / Table 9. Rolling forecasts with three estimation windows."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table
from volfactor.forecast import FACTORS, COMBINATIONS


if __name__ == "__main__":
    write_table('table4_table9_oos_r2', ['w5', 'w4', 'w6'], FACTORS + COMBINATIONS)
