"""Run the whole Parallel Performance Analyzer end to end:
    1. timing loop  -> results/raw_timings.csv
    2. metrics      -> results/metrics.csv  (+ table printed to the terminal)
    3. plots        -> figures/*.png

Usage:
    python src/main.py            full run: n = 10^6, 10^7, 10^8; p = 1, 2, 4, 8; 5 repeats
    python src/main.py --quick    small smoke test (n = 10^5, 10^6; 2 repeats)
"""
import argparse
import platform
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402
import plot  # noqa: E402
from timing import run_timings  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small, fast smoke test")
    args = ap.parse_args()

    if args.quick:
        sizes, procs, repeats = [10**5, 10**6], [1, 2, 4, 8], 2
    else:
        sizes, procs, repeats = [10**6, 10**7, 10**8], [1, 2, 4, 8], 5

    print(f"Workload: Option 3 - Monte-Carlo estimation of pi")
    print(f"Machine: {platform.processor()} | logical CPUs: {os.cpu_count()} | "
          f"{platform.system()} {platform.release()} | Python {platform.python_version()}")
    print(f"Sizes n = {sizes}, processes p = {procs}, repeats = {repeats}\n")

    start = time.perf_counter()
    print("[1/3] Timing runs")
    run_timings(sizes, procs, repeats, ROOT / "results" / "raw_timings.csv")
    print("\n[2/3] Metrics")
    metrics.main()
    print("\n[3/3] Plots")
    plot.main()
    print(f"\nDone in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()  # the __main__ guard is required for multiprocessing on Windows
