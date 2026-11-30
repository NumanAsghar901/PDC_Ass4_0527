#!/usr/bin/env bash
# Build and run every Q1 / Q2 MPI program (WSL 2 Ubuntu + MPICH).
# Usage: bash mpi_programs/run_all.sh
# Captured text output is written to ../outputs/<name>.txt
set -e
cd "$(dirname "$0")"
OUT=../outputs
mkdir -p "$OUT"

for src in q1a_chain q1b_ring_blocking q1b_ring_nonblocking q1c_alltoall \
           q2a_scatter_reduce_sum q2b_prime_counter q2c_matvec; do
    mpicc -O2 -o "$src" "$src.c"
done

run() {  # run <name> <np> <program> [args...]
    local name=$1 np=$2; shift 2
    echo "\$ mpirun -np $np $*" | tee "$OUT/$name.txt"
    mpirun -np "$np" "$@" 2>&1 | tee -a "$OUT/$name.txt"
    echo
}

run q1a_np4              4 ./q1a_chain
run q1b_blocking_np4     4 ./q1b_ring_blocking
run q1b_blocking_np6     6 ./q1b_ring_blocking
run q1b_nonblocking_np4  4 ./q1b_ring_nonblocking
run q1b_nonblocking_np6  6 ./q1b_ring_nonblocking
run q1c_np3              3 ./q1c_alltoall
run q2a_np1              1 ./q2a_scatter_reduce_sum
run q2a_np2              2 ./q2a_scatter_reduce_sum
run q2a_np4              4 ./q2a_scatter_reduce_sum
run q2b_np4              4 ./q2b_prime_counter 2 100000
run q2c_np2              2 ./q2c_matvec
run q2c_np4              4 ./q2c_matvec
