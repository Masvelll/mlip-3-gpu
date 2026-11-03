#!/bin/sh
# Link both serial MPI implementations and check that each keeps its datatype ABI.
# Optionally pass a LAMMPS src/STUBS directory to use its real implementation.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT HUP INT TERM
cxx=${CXX:-g++}

if [ "$#" -gt 0 ]; then
  host_stubs=$(CDPATH= cd -- "$1" && pwd)
else
  host_stubs=$build
  cat > "$build/mpi.h" <<'EOF'
// LAMMPS datatype values differ from MLIP's sizeof-based values.
#define MPI_COMM_WORLD 0
#define MPI_INT 1
#define MPI_DOUBLE 3
#define MPI_SUM 1
int MPI_Init(int*, char***);
int MPI_Finalize();
int MPI_Allreduce(void*, void*, int, int, int, int);
EOF
  cat > "$build/mpi.cpp" <<'EOF'
#include "mpi.h"
#include <cstring>
int MPI_Init(int*, char***) { return 0; }
int MPI_Finalize() { return 0; }
int MPI_Allreduce(void* src, void* dst, int n, int type, int, int) {
  // Include the conflicting encodings used by actual LAMMPS stubs.
  const int size = type == MPI_INT ? sizeof(int) :
                   type == MPI_DOUBLE ? sizeof(double) : type == 4 ? 1 : 16;
  std::memcpy(dst, src, n * size);
  return 0;
}
EOF
fi

cat > "$build/mlip.cpp" <<'EOF'
#include "common/mpi_stubs.h"
extern bool host_check();
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int src = 1000, dst = 0;
  MPI_Allreduce(&src, &dst, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  double in[2] = {1.25, 8.75}, out[2] = {0., -99.};
  MPI_Allreduce(in, out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  return !(dst == src && out[0] == in[0] && out[1] == -99. && host_check());
}
EOF
cat > "$build/host.cpp" <<'EOF'
#include "mpi.h"
bool host_check() {
  int argc = 0;
  char** argv = 0;
  MPI_Init(&argc, &argv);
  int src = 2000, dst = 0;
  MPI_Allreduce(&src, &dst, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  double in[2] = {2.5, 9.75}, out[2] = {0., -99.};
  MPI_Allreduce(in, out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  return dst == src && out[0] == in[0] && out[1] == -99.;
}
EOF
"$cxx" -std=c++11 -I"$root/src" -I"$host_stubs" \
  "$build/mlip.cpp" "$build/host.cpp" "$host_stubs/mpi.cpp" \
  "$root/src/common/mpi_stubs.cpp" -o "$build/check"
"$build/check"
echo "MLIP and host MPI stubs link and reduce correctly"
