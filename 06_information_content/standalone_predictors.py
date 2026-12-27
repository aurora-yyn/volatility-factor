"""Appendix G.27. Additional controls relative to HAR."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table



if __name__ == "__main__":
    write_table('appendix_standalone_predictors', ['industry'], ['VIX', 'EPU', 'SKEW'])
