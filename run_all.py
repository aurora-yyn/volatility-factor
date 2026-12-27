#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run all scripts in order to reproduce every table and figure of the paper.

Usage
-----
    python run_all.py              # run everything
    python run_all.py --list       # list all steps
    python run_all.py --from 12    # start from step 12

The output of each step is written to ``outputs/logs/``.
"""

from __future__ import annotations

import os
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "outputs" / "logs"

#: (script, arguments, what it reproduces)
STEPS = [
    ("04_out_of_sample/build_predictions.py", [], "Rebuild all rolling predictions"),
    ("02_data_description/basic_statistics.py", [], "Table 1"),
    ("02_data_description/long_memory_test.py", [], "Table 2"),
    ("02_data_description/acf_pacf_plot.py", [], "Figure 1"),
    ("02_data_description/factor_timeseries_plot.py", [], "Figure 2"),
    ("02_data_description/adf_test.py", [], "Tables A.17, A.18"),
    ("01_factor_construction/eigenvalue_ratio.py", [], "Figure 4"),
    ("01_factor_construction/eigenvalue_ratio.py", ["--gamma", "0.30"], "Figure H.17"),
    ("03_in_sample_results/in_sample_regression.py", [], "Table 3"),
    ("04_out_of_sample/oos_r2.py", [], "Tables 4, 9"),
    ("04_out_of_sample/regime_analysis.py", [], "Table 5, Figure 6"),
    ("04_out_of_sample/multi_factor_combinations.py", [], "Table 6"),
    ("04_out_of_sample/time_variation_r2.py", [], "Figure 5"),
    ("05_robustness/mcs_test.py", [], "Tables 7, 8"),
    ("05_robustness/correlation_matrix_factors.py", [], "Table 10"),
    ("06_information_content/incremental_correlation.py", [], "Table 11, Figure 8"),
    ("06_information_content/industry_factors.py", [], "Table 12"),
    ("06_information_content/incremental_predictability.py", [], "Table 13"),
    ("06_information_content/factor_loadings_plot.py", [], "Figures 7, B.9, B.10, F.13-F.16"),
    ("06_information_content/standalone_predictors.py", [], "Table G.27"),
    ("07_extensions/component_factors.py", [], "Tables 14, 15"),
    ("07_extensions/partial_variance_factors.py", [], "Table 16"),
    ("02_data_description/sector_composition_plot.py", [], "Figure 3"),
    ("07_extensions/component_factor_counts.py", [], "Figures E.11, E.12"),
    ("07_extensions/component_robustness.py", [], "Tables C.19-C.22, D.23"),
    ("07_extensions/component_summary_statistics.py", [], "Tables F.24-F.26"),
]


def main() -> None:
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONUTF8"] = "1"
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1, help="step to start from, default 1")
    ap.add_argument("--list", action="store_true", help="list the steps without running them")
    ap.add_argument("--cached", action="store_true", help="Use supplied forecasts, skip step 1")
    ap.add_argument("--jobs", type=int, default=2, help="Parallel forecast workers")
    ap.add_argument("--to", type=int, default=len(STEPS), help="Last step to run")
    args = ap.parse_args()
    if not 1 <= args.start <= args.to <= len(STEPS) or args.jobs < 1:
        ap.error("Check step range and worker count")

    if args.list:
        for i, (script, extra, what) in enumerate(STEPS, 1):
            print(f"{i:>2d}. {' '.join([script] + extra):<58s} {what}")
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for i, (script, extra, what) in enumerate(STEPS, 1):
        if i < args.start or i > args.to or (args.cached and i == 1):
            continue
        cmd = [sys.executable, script] + extra
        log = LOG_DIR / f"step{i:02d}_{Path(script).stem}{'_' + '_'.join(extra) if extra else ''}.log"
        print(f"[{i:>2d}/{len(STEPS)}] {what:<40s}", end=" ", flush=True)
        if i == 1:
            cmd += ["--jobs", str(args.jobs)]
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            ret = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"{time.time() - t0:>6.0f}s")
        if ret != 0:
            print(f"\nStep {i} failed; see {log}\nAfter fixing it, continue with `python run_all.py --from {i}`.")
            sys.exit(ret)
    print(f"\nAll done in {(time.time() - t_all) / 60:.1f} min.")


if __name__ == "__main__":
    main()
