// Use the original parity checks with an MPI-enabled MLIP archive.
#include "common/comm.h"
#define main parity_main
#include "gpu/parity_test_gpu.cpp"
#undef main

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    int status = 1;
    try {
        status = parity_main(argc, argv);
    } catch (const MlipException& error) {
        std::fprintf(stderr, "Parity test error: %s\n", error.What());
    }
    MPI_Finalize();
    return status;
}
