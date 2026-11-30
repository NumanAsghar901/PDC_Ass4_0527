/*
 * Q1 - Program 1C: all-to-all (bidirectional) exchange using only
 * MPI_Send and MPI_Recv.
 *
 * local_data[i] = rank*10 + i,  i = 0..p-1
 * Process r sends local_data[j] to every j != r and stores the value it
 * gets from j in recv_buf[j] (recv_buf[r] is its own local_data[r]).
 * Expected: on process j, recv_buf[i] == i*10 + j.
 *
 * DEADLOCK-FREE STRATEGY (pairwise ordered exchange)
 * Each process visits its partners j in increasing order. For the pair
 * (r, j) the LOWER rank sends first and then receives, the HIGHER rank
 * receives first and then sends, so the two sides of a pair are never both
 * stuck in MPI_Send.
 * Why no cycle can form: take the unfinished pair (a,b), a<b, that is
 * smallest in (min,max) order. Every pair that a handles before b, and every
 * pair that b handles before a, is smaller and so already finished. Both a
 * and b are therefore working on (a,b) and it completes. By induction every
 * pair finishes, even if MPI_Send were fully synchronous (no buffering).
 *
 * Run: mpirun -np 3 ./q1c_alltoall
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h> /* usleep */
#include "mpi_check.h"

#define TAG_A2A 300

int main(int argc, char *argv[])
{
    int rank, size;

    /* MPI_Init: start the MPI runtime */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* MPI_Comm_set_errhandler: return error codes so MPI_CHECK can report them */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank: id of this process */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* MPI_Comm_size: number of processes */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    int *local_data = malloc(size * sizeof(int));
    int *recv_buf   = malloc(size * sizeof(int));
    if (!local_data || !recv_buf) {
        fprintf(stderr, "Process %d: out of memory\n", rank);
        /* MPI_Abort: kill every process, otherwise partners would wait forever */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    for (int i = 0; i < size; i++) local_data[i] = rank * 10 + i;
    recv_buf[rank] = local_data[rank]; /* the "message to myself" needs no MPI */

    for (int j = 0; j < size; j++) {
        if (j == rank) continue;
        if (rank < j) {
            /* Lower rank of the pair: MPI_Send local_data[j] to j first */
            MPI_CHECK(MPI_Send(&local_data[j], 1, MPI_INT, j, TAG_A2A, MPI_COMM_WORLD));
            /* then MPI_Recv j's value for us into recv_buf[j] */
            MPI_CHECK(MPI_Recv(&recv_buf[j], 1, MPI_INT, j, TAG_A2A, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        } else {
            /* Higher rank of the pair: MPI_Recv first, matching the partner's send */
            MPI_CHECK(MPI_Recv(&recv_buf[j], 1, MPI_INT, j, TAG_A2A, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            /* then MPI_Send our value for j back to it */
            MPI_CHECK(MPI_Send(&local_data[j], 1, MPI_INT, j, TAG_A2A, MPI_COMM_WORLD));
        }
    }

    /* Check the rule recv_buf[i] == i*10 + rank on this process */
    int ok = 1;
    for (int i = 0; i < size; i++)
        if (recv_buf[i] != i * 10 + rank) ok = 0;

    /* Print in rank order. MPI_Barrier: exactly one rank prints per round */
    for (int r = 0; r < size; r++) {
        if (r == rank) {
            printf("Process %d: local_data = [", rank);
            for (int i = 0; i < size; i++) printf("%s%d", i ? ", " : "", local_data[i]);
            printf("]  recv_buf = [");
            for (int i = 0; i < size; i++) printf("%s%d", i ? ", " : "", recv_buf[i]);
            printf("]  check recv_buf[i] == i*10+%d: %s\n", rank, ok ? "PASS" : "FAIL");
            fflush(stdout);
            usleep(20000); /* give mpirun time to forward this line before the next rank prints */
        }
        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    /* MPI_Reduce with MPI_LAND: root learns whether every process passed */
    int all_ok = 0;
    MPI_CHECK(MPI_Reduce(&ok, &all_ok, 1, MPI_INT, MPI_LAND, 0, MPI_COMM_WORLD));
    if (rank == 0)
        printf("Overall verification across %d processes: %s\n", size, all_ok ? "PASS" : "FAIL");

    free(local_data);
    free(recv_buf);

    /* MPI_Finalize: shut MPI down */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
