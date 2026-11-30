/*
 * Q2 - Program 2B: distributed prime counter with MPI_Bcast and MPI_Gather.
 *
 * Root reads a and b from the command line and broadcasts both in ONE
 * MPI_Bcast (packed into int range[2]). With chunk = ceil((b-a+1)/p),
 * process r checks [a + r*chunk, a + (r+1)*chunk - 1], clipped to b.
 * MPI_Gather collects the local counts into counts[p] on root.
 *
 * Run: mpirun -np 4 ./q2b_prime_counter 2 100000
 */
#include <stdio.h>
#include <stdlib.h>
#include "mpi_check.h"

/* Trial division by 2, 3 and then numbers of the form 6k +/- 1 */
static int is_prime(int n)
{
    if (n < 2) return 0;
    if (n < 4) return 1;
    if (n % 2 == 0 || n % 3 == 0) return 0;
    for (long long d = 5; d * d <= n; d += 6)
        if (n % d == 0 || n % (d + 2) == 0) return 0;
    return 1;
}

int main(int argc, char *argv[])
{
    int rank, size;
    int range[2] = {0, 0}; /* range[0] = a, range[1] = b */

    /* MPI_Init: start the MPI runtime */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* MPI_Comm_set_errhandler: return error codes so MPI_CHECK can report them */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank: id of this process */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* MPI_Comm_size: number of processes */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (rank == 0) {
        if (argc != 3) {
            fprintf(stderr, "Usage: %s <a> <b>\n", argv[0]);
            /* MPI_Abort: the other ranks would otherwise wait in MPI_Bcast */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        range[0] = atoi(argv[1]);
        range[1] = atoi(argv[2]);
        if (range[0] > range[1]) {
            fprintf(stderr, "Error: need a <= b (got a=%d, b=%d)\n", range[0], range[1]);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    /* MPI_Bcast: ONE call sends both a and b (2-element array) from root to all */
    MPI_CHECK(MPI_Bcast(range, 2, MPI_INT, 0, MPI_COMM_WORLD));
    int a = range[0], b = range[1];

    int total_numbers = b - a + 1;
    int chunk = (total_numbers + size - 1) / size; /* ceiling division */
    int lo = a + rank * chunk;
    int hi = a + (rank + 1) * chunk - 1;
    if (hi > b) hi = b; /* the last process may get a shorter range */

    int local_count = 0;
    for (int n = lo; n <= hi; n++) local_count += is_prime(n);

    int *counts = NULL;
    if (rank == 0) {
        counts = malloc(size * sizeof(int));
        if (!counts) { fprintf(stderr, "Root: out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    /* MPI_Gather: every process sends its local_count, root stores them in counts[] */
    MPI_CHECK(MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD));

    if (rank == 0) {
        int total = 0;
        for (int r = 0; r < size; r++) {
            int rlo = a + r * chunk, rhi = a + (r + 1) * chunk - 1;
            if (rhi > b) rhi = b;
            printf("Process %d: range [%d, %d] -> %d primes\n", r, rlo, rhi, counts[r]);
            total += counts[r];
        }
        printf("Total primes between %d and %d: %d\n", a, b, total);
        if (a == 2 && b == 100000)
            printf("Known value pi(100000) = 9592 -> %s\n", total == 9592 ? "PASS" : "FAIL");
        free(counts);
    }

    /* MPI_Finalize: shut MPI down */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
