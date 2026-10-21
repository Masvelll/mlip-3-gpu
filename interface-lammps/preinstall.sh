#!/bin/sh
# Copies the MLIP interface library and the USER-MLIP package into a LAMMPS tree.
#
#   ./preinstall.sh <path-to-lammps>
#
# The library is taken from ./lib_mlip_interface.a if present, otherwise from the MLIP
# build in the parent directory (../lib/lib_mlip_interface.a, made by `make libinterface`
# or `make libinterface-gpu`). Optional environment variables:
#   MLIP_CUDA_LIBDIR        directory with libcudart.so (default: CUDA_LIBDIR from
#                           ../make/config.mk when MLIP was configured with --gpu)
#   LAMMPS_EXTRA_PACKAGES   extra LAMMPS packages to enable, e.g. "REPLICA EXTRA-DUMP PHONON"

LAMMPS_PATH=$1
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"

if [ -f "lib_mlip_interface.a" ]; then
  MLIP_LIB="$here/lib_mlip_interface.a"
elif [ -f "../lib/lib_mlip_interface.a" ]; then
  MLIP_LIB="$here/../lib/lib_mlip_interface.a"
else
  echo "Error: lib_mlip_interface.a not found."
  echo "       Build it with 'make libinterface' (or 'make libinterface-gpu') in the MLIP root folder."
  exit 1
fi
if [ ! -d "$LAMMPS_PATH/src" ]; then echo "Error: run ./preinstall.sh <path-to-lammps>"; exit 1; fi

# Old serial archives export global C++ MPI symbols with MLIP-specific datatype
# encodings. Weakening those symbols makes MLIP call LAMMPS's incompatible stubs.
# Require an archive built with the private mlip_serial_mpi namespace instead.
if nm -C --defined-only "$MLIP_LIB" 2>/dev/null | grep -Eq '[[:space:]][TW][[:space:]]MPI_Init\('; then
  echo "Error: the MLIP archive contains legacy MPI stubs incompatible with LAMMPS."
  echo "       Rebuild with 'make libinterface' using the updated MLIP sources."
  echo "       Replace any older interface-lammps/lib_mlip_interface.a copy."
  exit 1
fi

# CUDA runtime link flags, only for a GPU-enabled MLIP library
CUDA_LINK=""
if nm "$MLIP_LIB" 2>/dev/null | grep -q "mtpr_cuda_upload"; then
  if [ -z "$MLIP_CUDA_LIBDIR" ] && [ -f ../make/config.mk ]; then
    MLIP_CUDA_LIBDIR=$(sed -n 's/^CUDA_LIBDIR *= *//p' ../make/config.mk | tail -1)
  fi
  if [ -z "$MLIP_CUDA_LIBDIR" ] || [ ! -e "$MLIP_CUDA_LIBDIR/libcudart.so" ]; then
    echo "Error: the MLIP library has GPU support but libcudart.so was not found."
    echo "       Set MLIP_CUDA_LIBDIR to the directory containing it."
    exit 1
  fi
  CUDA_LINK="-L$MLIP_CUDA_LIBDIR -lcudart -Wl,-rpath,$MLIP_CUDA_LIBDIR"
  echo "MLIP library has GPU support; linking libcudart from $MLIP_CUDA_LIBDIR"
fi

echo "Using MLIP library $MLIP_LIB"
mkdir -p $LAMMPS_PATH/lib/mlip
cp "$MLIP_LIB" $LAMMPS_PATH/lib/mlip/lib_mlip_interface.a
sed "s|@MLIP_CUDA_LINK@|$CUDA_LINK|" LAMMPS/Makefile.lammps.template > $LAMMPS_PATH/lib/mlip/Makefile.lammps
cp -r LAMMPS/USER-MLIP/ $LAMMPS_PATH/src/
cp LAMMPS/Install.sh $LAMMPS_PATH/src/USER-MLIP/
cp LAMMPS/README $LAMMPS_PATH/src/USER-MLIP/
cd $LAMMPS_PATH/src
make no-user-mlip
make yes-user-mlip
for pkg in $LAMMPS_EXTRA_PACKAGES; do
  make no-$pkg
  make yes-$pkg
done
