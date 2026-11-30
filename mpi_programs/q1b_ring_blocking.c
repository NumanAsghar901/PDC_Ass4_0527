/*
 * Q1 - Program 1B, Version 1: ring with BLOCKING MPI_Send / MPI_Recv.
 *
 * Every process sends its rank to next = (rank+1)%p and receives from
 * prev = (rank-1+p)%p. If every process called MPI_Send first, all of them
 * could block inside MPI_Send waiting for a matching receive (large messages,
 * or a synchronous send) and the program would deadlock. To break the cycle
 * the calls are ordered: even ranks send then receive, odd ranks receive then
 * send, so every even sender meets an odd receiver that is already waiting.
 * (With odd p, ranks p-1 and 0 are both even, but rank 0's send to odd rank 1
 * completes first, rank 0 then posts its receive and the chain still unwinds.)
 *
 * Run: mpirun -np 4 ./q1b_ring_blocking   and   mpirun -np 6 ./q1b_ring_blocking
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h> /* usleep */
#include "mpi_check.h"

#define TAG_RING 200

int main(int argc, char *argv[])
{
    int rank, size, sent, received;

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

    if (rank % 2 == 0) {
        /* Even rank, MPI_Send first: may block until the odd neighbour receives */
        MPI_CHECK(MPI_Send(&sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
        /* then MPI_Recv the value coming from the previous process */
        MPI_CHECK(MPI_Recv(&received, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    } else {
        /* Odd rank, MPI_Recv first: this releases the even sender */
        MPI_CHECK(MPI_Recv(&received, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        /* then MPI_Send our own rank to the next process */
        MPI_CHECK(MPI_Send(&sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
    }

    /* Print in rank order so both versions give the same readable output.
       MPI_Barrier: everyone waits, so exactly one rank prints per round */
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
