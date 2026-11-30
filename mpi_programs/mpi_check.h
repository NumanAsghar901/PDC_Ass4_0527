/*
 * mpi_check.h - small error-handling helper shared by all MPI programs.
 *
 * By default MPI aborts on any error (MPI_ERRORS_ARE_FATAL). Each program
 * switches MPI_COMM_WORLD to MPI_ERRORS_RETURN so every MPI call returns an
 * error code, and MPI_CHECK turns a failed call into a readable message
 * (MPI_Error_string) followed by MPI_Abort, so no process is left hanging.
 */
#ifndef MPI_CHECK_H
#define MPI_CHECK_H
#include <mpi.h>
#include <stdio.h>
#define MPI_CHECK(call) \
    do { \
        int mpi_err_ = (call); \
        if (mpi_err_ != MPI_SUCCESS) { \
            char msg_[MPI_MAX_ERROR_STRING]; \
            int len_ = 0; \
            /* MPI_Error_string: turn the error code into readable text */ \
            MPI_Error_string(mpi_err_, msg_, &len_); \
            fprintf(stderr, "MPI error in %s at %s:%d: %s\n", #call, \
                    __FILE__, __LINE__, msg_); \
            /* MPI_Abort: stop every process in the communicator */ \
            MPI_Abort(MPI_COMM_WORLD, mpi_err_); \
        } \
    } while (0)
#endif
