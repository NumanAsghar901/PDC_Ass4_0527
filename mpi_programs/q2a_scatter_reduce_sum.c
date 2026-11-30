/*
 * Q2 - Program 2A: parallel array sum with MPI_Scatter and MPI_Reduce.
 *
 * Root builds arr[i] = i + 1 for N = 1,000,000 elements, scatters equal
 * chunks, every process sums its chunk, and MPI_Reduce(MPI_SUM) combines the
 * partial sums at root. Root checks the result against N*(N+1)/2.
 * The parallel section (scatter + local sum + reduce) is timed with MPI_Wtime.
 *
 * Run: mpirun -np 1 ./q2a_scatter_reduce_sum   (also -np 2 and -np 4)
 */
#include <stdio.h>
#include <stdlib.h>
#include "mpi_check.h"

#define N 1000000

int main(int argc, char *argv[])
{
    int rank, size;
    int *arr = NULL;

    /* MPI_Init: start the MPI runtime */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* MPI_Comm_set_errhandler: return error codes so MPI_CHECK can report them */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank: id of this process */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* MPI_Comm_size: number of processes */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    /* MPI_Scatter sends the same count to everybody, so N must divide evenly */
    if (N % size != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: N = %d is not divisible by p = %d\n", N, size);
        /* MPI_Finalize: clean shutdown before the error exit */
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int chunk = N / size;

    if (rank == 0) {
        arr = malloc((size_t)N * sizeof(int));
        if (!arr) { fprintf(stderr, "Root: out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int i = 0; i < N; i++) arr[i] = i + 1;
    }
    int *local = malloc((size_t)chunk * sizeof(int));
    if (!local) { fprintf(stderr, "P%d: out of memory\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }

    /* MPI_Barrier: line everyone up so the timer starts at the same moment */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    /* MPI_Wtime: wall-clock time in seconds, start of the parallel section */
    double t0 = MPI_Wtime();

    /* MPI_Scatter: root sends 'chunk' ints to every process (itself included) */
    MPI_CHECK(MPI_Scatter(arr, chunk, MPI_INT, local, chunk, MPI_INT, 0, MPI_COMM_WORLD));

    long long local_sum = 0;
    for (int i = 0; i < chunk; i++) local_sum += local[i];

    /* MPI_Reduce: add up all local sums (MPI_SUM) into global_sum on root */
    long long global_sum = 0;
    MPI_CHECK(MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD));

    /* MPI_Wtime: end of the parallel section */
    double elapsed = MPI_Wtime() - t0;

    /* For display only (outside the timed section): MPI_Gather brings every
       local sum to root so they can be printed in rank order */
    long long *all_sums = NULL;
    if (rank == 0) {
        all_sums = malloc(size * sizeof(long long));
        if (!all_sums) { fprintf(stderr, "Root: out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    MPI_CHECK(MPI_Gather(&local_sum, 1, MPI_LONG_LONG, all_sums, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD));

    if (rank == 0) {
        for (int r = 0; r < size; r++)
            printf("Process %d: elements %d..%d, local sum = %lld\n",
                   r, r * chunk + 1, (r + 1) * chunk, all_sums[r]);
        free(all_sums);
        long long expected = (long long)N * (N + 1) / 2;
        printf("p = %d | global sum = %lld | expected N(N+1)/2 = %lld | %s\n",
               size, global_sum, expected, global_sum == expected ? "PASS" : "FAIL");
        printf("Elapsed time (scatter + local sum + reduce): %.6f s\n", elapsed);
        free(arr);
    }
    free(local);

    /* MPI_Finalize: shut MPI down */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
