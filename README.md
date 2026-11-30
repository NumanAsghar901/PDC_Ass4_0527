# PDC Assignment 4 - Message-Passing Paradigm (Chapter 6)

Numan Asghar | F23-0527
Repository: https://github.com/NumanAsghar901/PDC_Ass4_0527

## Layout
    src/            main.py, workload.py, timing.py, metrics.py, plot.py   (Q3)
    results/        raw_timings.csv, metrics.csv, pool_startup.csv, metrics_table.txt
    figures/        generated plots (time, speedup, efficiency, overhead, dashboard)
    mpi_programs/   Q1 and Q2 MPI C programs, mpi_check.h, run_all.sh
    outputs/        captured Q1/Q2 program outputs (PNG)

## Environment
- Q1/Q2: C + MPICH 4.3.2 under WSL 2 Ubuntu (mpicc / mpirun)
- Q3: Python 3.13 with NumPy 2.3 and Matplotlib 3.10 (multiprocessing)
- Machine: AMD Ryzen 5 4500U (6 cores / 6 threads), 16 GB RAM, Windows 11 Pro

## Run
Q1 + Q2 (inside WSL / Linux with MPICH):

    bash mpi_programs/run_all.sh

Q3 (whole analysis with one command):

    pip install -r requirements.txt
    python src/main.py            # full run: n = 1e6, 1e7, 1e8; p = 1, 2, 4, 8; 5 repeats
    python src/main.py --quick    # small smoke test

`main.py` regenerates `results/raw_timings.csv`, `results/metrics.csv`,
`results/metrics_table.txt` and all figures in `figures/`.

## Q3 summary (Monte-Carlo pi, median of 5 runs)
For n = 1e8: speedup 1.997 (p=2), 3.862 (p=4), 5.016 (p=8); efficiency 0.998,
0.965, 0.627. p = 8 oversubscribes the 6 physical cores, so efficiency is capped
near 0.65. Small problems (n = 1e6) are dominated by fixed pool overhead.
See `results/metrics_table.txt` for the full table.
