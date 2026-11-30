"""Timing loop: run serial and parallel versions for every (n, p) and save
every single run to results/raw_timings.csv.

Columns: workload, n, p, run, time_sec
    workload = "serial"   -> the T_S runs (p is written as 1)
    workload = "parallel" -> the T_P runs with p worker processes

Fair-measurement measures:
  * One worker pool per p is started (and warmed up) BEFORE any timing; its
    start-up time goes to results/pool_startup.csv as a separate overhead.
  * The CPU is kept busy for a few seconds first, so a laptop CPU has already
    reached its boost clock when the first timed run starts.
  * Runs are interleaved: inside each repeat the serial version and every p
    run back to back. Clock-speed or thermal drift then affects T_S and T_P
    equally instead of favouring whichever was measured later.
"""
import csv
import math
import time
from pathlib import Path

from workload import pi_parallel, pi_serial, start_pool

FIELDS = ["workload", "n", "p", "run", "time_sec"]
WARMUP_SEC = 3.0


def _timed(fn, *args):
    t0 = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - t0, result


def run_timings(sizes, procs, repeats, out_csv):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows, startup, pools = [], [], {}
    try:
        for p in procs:
            t, pools[p] = _timed(start_pool, p)
            startup.append({"p": p, "startup_sec": f"{t:.6f}"})
            print(f"  pool p={p}: start-up {t:.3f} s (measured separately)")

        print(f"  warming up the CPU for {WARMUP_SEC:.0f} s ...")
        t_end = time.perf_counter() + WARMUP_SEC
        while time.perf_counter() < t_end:
            pi_serial(10**6)
            pi_parallel(pools[max(procs)], 10**6, max(procs))

        for n in sizes:
            for run in range(1, repeats + 1):
                t, est = _timed(pi_serial, n)
                rows.append({"workload": "serial", "n": n, "p": 1, "run": run, "time_sec": t})
                print(f"  serial   n={n:>11,}      run {run}: {t:8.4f} s  pi~{est:.6f}")
                for p in procs:
                    t, est = _timed(pi_parallel, pools[p], n, p)
                    rows.append({"workload": "parallel", "n": n, "p": p, "run": run, "time_sec": t})
                    print(f"  parallel n={n:>11,} p={p:<2} run {run}: {t:8.4f} s  "
                          f"pi~{est:.6f} |err|={abs(est - math.pi):.2e}")
    finally:
        for pool in pools.values():
            pool.close()
            pool.join()

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "time_sec": f"{r['time_sec']:.6f}"})
    with (out_csv.parent / "pool_startup.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["p", "startup_sec"])
        writer.writeheader()
        writer.writerows(startup)
    return out_csv
