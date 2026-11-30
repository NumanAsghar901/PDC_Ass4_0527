"""Monte-Carlo estimation of pi (Option 3): serial and parallel versions.

Throw n random points into the unit square and count how many land inside
the quarter circle x^2 + y^2 <= 1. That fraction approaches pi/4.

Serial (T_S): one process, NumPy-vectorised. Samples are generated in blocks of
65,536 into two buffers that are reused, and all arithmetic is done in place,
so the working set (2 x 512 KB) stays in the CPU cache and no memory is
allocated inside the loop. On the test machine this was about 2x faster than
the first version (1,000,000-sample blocks with fresh arrays each time) and far
faster than a pure-Python loop, so it is used as T_S.

Parallel (T_P): a multiprocessing.Pool of p worker processes. The n samples are
split into p equal shares; every worker runs the same block kernel on its share
with an independent random stream (SeedSequence.spawn), and the parent adds up
the hit counts.
"""
from multiprocessing import Pool

import numpy as np

BLOCK = 1 << 16  # 65,536 samples per block: two float64 buffers of 512 KB each


def count_hits(n, seed):
    """Count points inside the quarter circle out of n samples (single process)."""
    rng = np.random.default_rng(seed)
    x = np.empty(BLOCK)
    y = np.empty(BLOCK)
    hits = 0
    remaining = n
    while remaining > 0:
        m = min(BLOCK, remaining)
        if m < BLOCK:  # last, shorter block
            x, y = x[:m], y[:m]
        rng.random(out=x)  # fill buffers in place, no new allocation
        rng.random(out=y)
        np.multiply(x, x, out=x)
        np.multiply(y, y, out=y)
        np.add(x, y, out=x)  # x now holds x^2 + y^2
        hits += int(np.count_nonzero(x <= 1.0))
        remaining -= m
    return hits


def _worker(args):
    n, seed = args
    return count_hits(n, seed)


def pi_serial(n, seed=12345):
    """Serial estimate of pi."""
    return 4.0 * count_hits(n, seed) / n


def split(n, p):
    """Split n samples into p shares whose sizes differ by at most one."""
    base, extra = divmod(n, p)
    return [base + (1 if i < extra else 0) for i in range(p)]


def _warmup(_):
    return 0


def start_pool(p):
    """Create a pool of p workers and make sure every worker has started.

    On Windows, multiprocessing uses 'spawn': every worker is a fresh Python
    interpreter that must import NumPy, which costs around a second. That cost
    is paid once per pool, so it is measured separately (see timing.py) rather
    than being counted again in every T_P run.
    """
    pool = Pool(processes=p)
    pool.map(_warmup, range(p), chunksize=1)
    return pool


def pi_parallel(pool, n, p, seed=12345):
    """Parallel estimate of pi: split n samples over the p workers of 'pool'.

    The measured time covers task creation, sending tasks to the workers
    (pickling), the computation, collecting the results and the final sum.
    """
    seeds = np.random.SeedSequence(seed).spawn(p)
    tasks = list(zip(split(n, p), seeds))
    hits = sum(pool.map(_worker, tasks, chunksize=1))
    return 4.0 * hits / n
