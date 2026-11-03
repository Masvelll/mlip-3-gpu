#ifndef MLIP_MPI_STUBS_H
#define MLIP_MPI_STUBS_H


#ifdef MLIP_MPI
#   include <mpi.h>
#else

#include "utils.h"


#define MPI_COMM_WORLD     0
#define MPI_SUCCESS        0
#define MPI_INT            (sizeof(int))
#define MPI_DOUBLE         (sizeof(double))
#define MPI_C_BOOL         (sizeof(bool))


enum { MPI_MAX, MPI_MIN, MPI_SUM };

typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef int MPI_Op;

// Serial MLIP can be linked into a host with its own MPI stubs (LAMMPS).
// Their datatype encodings differ, so these must never share linker symbols.
namespace mlip_serial_mpi {
int MPI_Init(int *, char ***);
int MPI_Finalize();
int MPI_Comm_rank(MPI_Comm, int *);
int MPI_Comm_size(MPI_Comm, int *);
void MPI_Barrier(MPI_Comm);
void MPI_Bcast(void* buffer, int count, MPI_Datatype datatype,
              int root, MPI_Comm comm);
void MPI_Reduce(void* sendbuf, void* recvbuf, int count,
               MPI_Datatype datatype, MPI_Op op, int root,
               MPI_Comm comm);
void MPI_Allreduce(void* sendbuf, void* recvbuf, int count,
                  MPI_Datatype datatype, MPI_Op op, MPI_Comm comm);
void MPI_Allgather(void* sendbuf, int sendcount,
                  MPI_Datatype sendtype, void* recvbuf, int recvcount,
                  MPI_Datatype recvtype, MPI_Comm comm);
void MPI_Allgatherv(void* sendbuf, int sendcount, MPI_Datatype sendtype, 
                    void* recvbuf, int* recvcounts, int* displs, 
                    MPI_Datatype recvtype, MPI_Comm comm);
void MPI_Gather(void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, 
                   int recvcount, MPI_Datatype recvtype, int root, MPI_Comm comm);
void MPI_Gatherv(void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, 
                 int* recvcounts, int* displs, MPI_Datatype recvtype, int root, MPI_Comm comm);
}

using mlip_serial_mpi::MPI_Init;
using mlip_serial_mpi::MPI_Finalize;
using mlip_serial_mpi::MPI_Comm_rank;
using mlip_serial_mpi::MPI_Comm_size;
using mlip_serial_mpi::MPI_Barrier;
using mlip_serial_mpi::MPI_Bcast;
using mlip_serial_mpi::MPI_Reduce;
using mlip_serial_mpi::MPI_Allreduce;
using mlip_serial_mpi::MPI_Allgather;
using mlip_serial_mpi::MPI_Allgatherv;
using mlip_serial_mpi::MPI_Gather;
using mlip_serial_mpi::MPI_Gatherv;

#endif // MLIP_MPI

#endif // MPI_STUBS
