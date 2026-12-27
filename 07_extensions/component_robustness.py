"""Appendix Tables C.19–C.22 and D.23. The suffix 5 denotes log(CC) here."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table
from volfactor.forecast import FACTORS
from volfactor.panels import TAU


if __name__ == "__main__":
    write_table('tableC19_C22_tau_robustness', TAU, FACTORS)
    write_table('tableD23_logcc', ['continuous_5'], FACTORS)
