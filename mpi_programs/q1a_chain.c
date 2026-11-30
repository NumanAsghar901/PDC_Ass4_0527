/*
 * Q1 - Program 1A: point-to-point message chain (exactly 4 processes).
 *
 * P0: x = 42 --> P1: x*2 = 84 --> P2: x+10 = 94 --> P3 prints 94
 *
 * Each hop uses its own tag so a message can never be matched by the wrong
 * receive.
 * Build: mpicc q1a_chain.c -o q1a_chain
 * Run:   mpirun -np 4 ./q1a_chain
 */
#include <stdio.h>
#include <stdlib.h>
#include "mpi_check.h"

#define TAG_0_TO_1 101
#define TAG_1_TO_2 102
#define TAG_2_TO_3 103

int main(int argc, char *argv[])
{
    int rank, size, x, out;

    /* MPI_Init: start the MPI runtime; must come before any other MPI call */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* MPI_Comm_set_errhandler: make MPI calls return error codes instead of
       aborting, so MPI_CHECK can report them */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank: this process's id (0..size-1) in MPI_COMM_WORLD */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* MPI_Comm_size: total number of processes that were launched */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (size != 4) {
        if (rank == 0)
            fprintf(stderr, "Error: this program needs exactly 4 processes (got %d).\n", size);
        /* MPI_Finalize: shut MPI down cleanly before exiting with an error */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (rank == 0) {
        x = 42;
        /* MPI_Send: blocking send of 1 int to rank 1 with tag TAG_0_TO_1 */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 1, TAG_0_TO_1, MPI_COMM_WORLD));
        printf("Process 0: initialised x = %d, sent %d to P1\n", x, x);
    } else if (rank == 1) {
        /* MPI_Recv: blocking receive of 1 int from rank 0 with tag TAG_0_TO_1 */
        MPI_CHECK(MPI_Recv(&x, 1, MPI_INT, 0, TAG_0_TO_1, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        out = x * 2;
        /* MPI_Send: pass the doubled value to rank 2 with tag TAG_1_TO_2 */
        MPI_CHECK(MPI_Send(&out, 1, MPI_INT, 2, TAG_1_TO_2, MPI_COMM_WORLD));
        printf("Process 1: received %d from P0, sent %d (x*2) to P2\n", x, out);
    } else if (rank == 2) {
        /* MPI_Recv: wait for the value from rank 1 (tag TAG_1_TO_2) */
        MPI_CHECK(MPI_Recv(&x, 1, MPI_INT, 1, TAG_1_TO_2, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        out = x + 10;
        /* MPI_Send: pass the value plus 10 to rank 3 with tag TAG_2_TO_3 */
        MPI_CHECK(MPI_Send(&out, 1, MPI_INT, 3, TAG_2_TO_3, MPI_COMM_WORLD));
        printf("Process 2: received %d from P1, sent %d (x+10) to P3\n", x, out);
    } else { /* rank == 3 */
        MPI_Status status;
        /* MPI_Recv: last hop; keep the status to show the source and tag */
        MPI_CHECK(MPI_Recv(&x, 1, MPI_INT, 2, TAG_2_TO_3, MPI_COMM_WORLD, &status));
        printf("Process 3: received %d from P%d (tag %d). Final value = %d\n",
               x, status.MPI_SOURCE, status.MPI_TAG, x);
    }

    /* MPI_Finalize: release MPI resources; no MPI calls are allowed after it */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
