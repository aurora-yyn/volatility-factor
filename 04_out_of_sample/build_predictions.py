"""Rebuild rolling forecasts for Tables 4–10, 12–16 and the appendices."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from volfactor.panels import SPECS, HORIZONS, filename, generate
from volfactor.paths import ensure_output_dirs


def build(task):
    spec, h = task
    path = filename(spec, h)
    frame = generate(spec, h)
    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp)
    tmp.replace(path)
    print(path.name, len(frame), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', choices=SPECS, nargs='+', default=SPECS)
    parser.add_argument('-H', '--horizons', choices=HORIZONS, type=int, nargs='+', default=HORIZONS)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    ensure_output_dirs()
    tasks = [(s, h) for s in args.spec for h in args.horizons]
    if args.jobs == 1:
        for task in tasks:
            build(task)
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(build, tasks))
