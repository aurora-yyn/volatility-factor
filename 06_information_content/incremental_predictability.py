"""Table 13. Benchmark is HAR with the corresponding control."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volfactor.results import write_table



if __name__ == "__main__":
    models = [f'{c}-VF{j}' for c in ['EPU', 'VIX', 'SKEW'] for j in range(1, 5)]
    write_table('table13_incremental', ['industry'], models, incremental=True)
