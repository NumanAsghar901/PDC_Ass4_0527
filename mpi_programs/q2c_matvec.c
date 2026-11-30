/*
 * Q2 - Program 2C: parallel matrix-vector multiplication y = A x.
 *
 * Root builds an 8x8 matrix A[i][j] = i + j and x[i] = i + 1.
 * MPI_Bcast sends x to everyone, MPI_Scatter hands M/p rows of A to each
 * process, each process computes its part of y, and MPI_Gather assembles y
 * on root. Root also computes y serially and compares element by element.
 *
 * Run: mpirun -np 2 ./q2c_matvec   and   mpirun -np 4 ./q2c_matvec
 */
#include <stdio.h>
#include <stdlib.h>
#include "mpi_check.h"

#define M 8

int main(int argc, char *argv[])
{
    int rank, size;
    double A[M * M]; /* row-major: A[i*M + j]; only filled on root */
    double x[M];
    double y[M];     /* parallel result, valid on root */

    /* MPI_Init: start the MPI runtime */
    MPI_CHECK(MPI_Init(&argc, &argv));
    /* MPI_Comm_set_errhandler: return error codes so MPI_CHECK can report them */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank: id of this process */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* MPI_Comm_size: number of processes */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (M % size != 0) {
        if (rank == 0) fprintf(stderr, "Error: M = %d must be divisible by p = %d\n", M, size);
        /* MPI_Finalize: clean shutdown before the error exit */
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int rows = M / size;

    if (rank == 0) {
        for (int i = 0; i < M; i++) {
            x[i] = i + 1;
            for (int j = 0; j < M; j++) A[i * M + j] = i + j;
        }
    }

    /* MPI_Bcast: copy the whole vector x from root to every process */
    MPI_CHECK(MPI_Bcast(x, M, MPI_DOUBLE, 0, MPI_COMM_WORLD));

    double local_A[M * M]; /* big enough for any p; uses rows*M entries */
    double local_y[M];
    /* MPI_Scatter: give each process 'rows' consecutive rows (rows*M doubles) */
    MPI_CHECK(MPI_Scatter(A, rows * M, MPI_DOUBLE, local_A, rows * M, MPI_DOUBLE, 0, MPI_COMM_WORLD));

    for (int i = 0; i < rows; i++) {
        local_y[i] = 0.0;
        for (int j = 0; j < M; j++) local_y[i] += local_A[i * M + j] * x[j];
    }

    /* MPI_Gather: collect every local_y block, in rank order, into y on root */
    MPI_CHECK(MPI_Gather(local_y, rows, MPI_DOUBLE, y, rows, MPI_DOUBLE, 0, MPI_COMM_WORLD));

    if (rank == 0) {
        double y_serial[M];
        int match = 1;
        for (int i = 0; i < M; i++) {
            y_serial[i] = 0.0;
            for (int j = 0; j < M; j++) y_serial[i] += A[i * M + j] * x[j];
            if (y_serial[i] != y[i]) match = 0;
        }
        printf("p = %d, each process handled %d row(s)\n", size, rows);
        printf("Parallel y = [");
        for (int i = 0; i < M; i++) printf("%s%.0f", i ? ", " : "", y[i]);
        printf("]\nSerial   y = [");
        for (int i = 0; i < M; i++) printf("%s%.0f", i ? ", " : "", y_serial[i]);
        printf("]\nParallel result matches serial result: %s\n", match ? "PASS" : "FAIL");
    }

    /* MPI_Finalize: shut MPI down */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
