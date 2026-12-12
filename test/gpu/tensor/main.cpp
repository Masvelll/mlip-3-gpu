// The non-MPI GPU drivers also work with the MPI library after initialization.
#include "common/comm.h"
#include <exception>
#include <iostream>
#define main test_main
#include TEST_HEADER
#undef main

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    int status = 1;
    try {
        status = test_main(argc, argv);
    } catch (MlipException& err) {
        std::cerr << err.What() << std::endl;
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
    }
    MPI_Finalize();
    return status;
}
