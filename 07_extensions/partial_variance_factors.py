#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Table 16 — factors extracted from the realized partial variances of the stocks (§6.3).

Each stock's realized variance is split into five realized partial variances by quantile ranges of its
high-frequency returns (Bollerslev et al., 2022). Every range gives one panel of the 332 stocks and one
panel of the table:

    Panel A  RV_ExtremeNeg    < 10th percentile   extreme negative returns
    Panel B  RV_ModerateNeg   10th – 40th
    Panel C  RV_Neutral       40th – 60th
    Panel D  RV_ModeratePos   60th – 90th
    Panel E  RV_ExtremePos    > 90th              extreme positive returns

Factors are extracted from each panel as in Tables 14 / 15: four PCA factors (PVF1–PVF4) and four sPCA
factors (PsVF1–PsVF4), added to HAR one at a time and evaluated against the HAR benchmark of Table 4.

Setup
-----
1. Panels are logged after zeros are replaced by the smallest non-zero value of the stock's series; a stock
   whose partial variance is zero throughout is left out of the panel (``COMPONENTS`` in ``volfactor.io``).
2. Full 2004–2016 sample.
3. Table 16 reports the Clark–West statistic (``cw_stat``); p-values are two-sided.

Usage
-----
    python 07_extensions/partial_variance_factors.py
    python 07_extensions/partial_variance_factors.py --jobs 4          # four combinations at a time
    python 07_extensions/partial_variance_factors.py -c RV_Neutral -H 1
    python 07_extensions/partial_variance_factors.py --resume          # continue from existing results
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from component_factors import run_one
from volfactor.paths import TABLES_DIR, ensure_output_dirs

HORIZONS = (1, 5, 22)

#: Panel of Table 16 -> key of the partial variance panel in ``volfactor.io.COMPONENTS``
PANELS = {
    "RV_ExtremeNeg": "extreme_neg",
    "RV_ModerateNeg": "moderate_neg",
    "RV_Neutral": "neutral",
    "RV_ModeratePos": "moderate_pos",
    "RV_ExtremePos": "extreme_pos",
}

#: Row labels of Table 16: PCA factors PVF1–PVF4, sPCA factors PsVF1–PsVF4
PREFIXES = ("PVF", "PsVF")

OUTPUT = TABLES_DIR / "table16_partial_variances.csv"


def run_task(task: tuple, window_years: int) -> tuple[tuple, pd.DataFrame, str]:
    """Run one (panel, horizon) combination; returns its rows and the printed output."""
    panel, h = task
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        frame = run_one(PANELS[panel], h, window_years, end_year=-1, prefixes=PREFIXES)
    frame["component"] = panel
    return task, frame, buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("-c", "--components", nargs="+", default=list(PANELS),
                    choices=list(PANELS), help="partial variance panels, default: all five")
    ap.add_argument("-H", "--horizons", type=int, nargs="+", default=list(HORIZONS),
                    choices=list(HORIZONS), help="forecast horizons in days, default 1 5 22")
    ap.add_argument("-w", "--window", type=int, default=5, help="estimation window in years, default 5")
    ap.add_argument("--jobs", type=int, default=1,
                    help="number of combinations run in parallel, default 1")
    ap.add_argument("--resume", action="store_true",
                    help="continue from existing results, skipping completed combinations")
    args = ap.parse_args()

    ensure_output_dirs()

    # Results are saved after each combination, so an interrupted run can be continued with --resume.
    frames, done = [], set()
    if args.resume and OUTPUT.exists():
        prev = pd.read_csv(OUTPUT)
        frames.append(prev)
        done = set(zip(prev["component"], prev["horizon"]))
        print(f"Continuing {OUTPUT.name}: {len(done)} combinations already done")

    todo = [(p, h) for p in args.components for h in args.horizons if (p, h) not in done]
    print(f"{len(todo)} combinations to run, {args.jobs} at a time\n")

    def save(task, frame, text, seconds):
        panel, h = task
        print(f"=== {panel} / horizon={h}d ({seconds:.0f}s) " + "=" * 30)
        print(text, end="")
        frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(OUTPUT, index=False)
        sys.stdout.flush()

    t_all = time.time()
    if args.jobs <= 1:
        for task in todo:
            t0 = time.time()
            save(*run_task(task, args.window), time.time() - t0)
    else:
        # One BLAS thread per worker, so that the workers do not compete for cores
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_task, task, args.window): time.time() for task in todo}
            for fut in as_completed(futures):
                save(*fut.result(), time.time() - futures[fut])

    if frames:
        # Rows in the order of the table: Panels A–E, horizons 1 / 5 / 22
        table = pd.concat(frames, ignore_index=True)
        order = {panel: i for i, panel in enumerate(PANELS)}
        table = table.sort_values(
            ["component", "horizon"], key=lambda s: s.map(order) if s.name == "component" else s,
            kind="stable",
        )
        table.to_csv(OUTPUT, index=False)
        print(f"-> {OUTPUT}")
    print(f"\nTotal time {(time.time() - t_all) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
