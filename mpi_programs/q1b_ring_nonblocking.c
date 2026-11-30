/*
 * Q1 - Program 1B, Version 2: ring with NON-BLOCKING MPI_Isend / MPI_Irecv.
 *
 * Each process posts its receive and its send without waiting, then calls
 * MPI_Waitall. Neither call blocks, so no process can get stuck waiting for
 * another to reach a matching call. The ring is deadlock-free for any p and
 * needs no even/odd ordering.
 *
 * Run: mpirun -np 4 ./q1b_ring_nonblocking   and   mpirun -np 6 ./q1b_ring_nonblocking
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h> /* usleep */
#include "mpi_check.h"

#define TAG_RING 200

int main(int argc, char *argv[])
{
    int rank, size, sent, received;
    MPI_Request reqs[2];
    MPI_Status stats[2];

    /* MPI_Init: start the MPI runtime */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* MPI_Comm_set_errhandler: return error codes so MPI_CHECK can report them */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank: id of this process */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* MPI_Comm_size: number of processes in the ring */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (size < 2) {
        if (rank == 0) fprintf(stderr, "Error: a ring needs at least 2 processes.\n");
        /* MPI_Finalize: clean shutdown before the error exit */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;
    sent = rank;

    /* MPI_Irecv: post the receive from prev; returns at once with reqs[0] */
    MPI_CHECK(MPI_Irecv(&received, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, &reqs[0]));
    /* MPI_Isend: start sending our rank to next; returns at once with reqs[1].
       'sent' must not change until this request has completed */
    MPI_CHECK(MPI_Isend(&sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD, &reqs[1]));
    /* MPI_Waitall: block until both the send and the receive are complete */
    MPI_CHECK(MPI_Waitall(2, reqs, stats));

    /* Print in rank order. MPI_Barrier: exactly one rank prints per round */
    for (int r = 0; r < size; r++) {
        if (r == rank) {
            printf("Process %d: sent %d to P%d, received %d from P%d\n",
                   rank, sent, next, received, prev);
            fflush(stdout);
            usleep(20000); /* give mpirun time to forward this line before the next rank prints */
        }
        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    /* MPI_Finalize: shut MPI down */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
