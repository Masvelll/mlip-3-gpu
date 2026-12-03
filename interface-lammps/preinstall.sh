#!/bin/sh
# Copies the MLIP interface library and the USER-MLIP package into a LAMMPS tree.
#
#   ./preinstall.sh <path-to-lammps>
#
# The library is taken from ./lib_mlip_interface.a if present, otherwise from the MLIP
# build in the parent directory (../lib/lib_mlip_interface.a, made by `make libinterface`
# or `make libinterface-gpu`). Optional environment variables:
#   MLIP_SYSLIB             BLAS/Fortran runtime link flags for LAMMPS (default: INTERFACE_SYSLIB
#                           from ../make/config.mk, or inferred from the archive)
#   MLIP_CUDA_LIBDIR        directory with libcudart.so (default: CUDA_LIBDIR from
#                           ../make/config.mk when MLIP was configured with --gpu)
#   LAMMPS_EXTRA_PACKAGES   extra LAMMPS packages to enable, e.g. "REPLICA EXTRA-DUMP PHONON"

LAMMPS_PATH=$1
if [ -n "$LAMMPS_PATH" ] && [ -d "$LAMMPS_PATH" ]; then
  LAMMPS_PATH=$(cd "$LAMMPS_PATH" && pwd) || exit 1
fi
here=$(cd "$(dirname "$0")" && pwd) || exit 1
cd "$here" || exit 1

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

# BLAS / Fortran runtime link flags, matching how MLIP was configured
if [ -n "${MLIP_SYSLIB+x}" ]; then
  BASE_SYSLIB="$MLIP_SYSLIB"
elif [ -f ../make/config.mk ] && grep -q '^INTERFACE_SYSLIB *=' ../make/config.mk; then
  BASE_SYSLIB=$(sed -n 's/^INTERFACE_SYSLIB *= *//p' ../make/config.mk | tail -1)
elif [ -f ../make/config.mk ]; then
  if grep -q -- '-lifcore' ../make/config.mk; then
    BASE_SYSLIB="-lifcore"
  elif grep -q -- '-lgfortran' ../make/config.mk; then
    BASE_SYSLIB="-lgfortran"
  else
    BASE_SYSLIB=""
  fi
elif nm -u "$MLIP_LIB" 2>/dev/null | grep -q '_gfortran_'; then
  BASE_SYSLIB="-lgfortran"
elif nm -u "$MLIP_LIB" 2>/dev/null | grep -Eq '(^|[[:space:]])_?for_(write|stop)'; then
  BASE_SYSLIB="-lifcore"
else
  BASE_SYSLIB=""
fi

# CUDA runtime link flags, only for a GPU-enabled MLIP library
CUDA_LINK=""
if nm "$MLIP_LIB" 2>/dev/null | grep -q "mtpr_cuda_upload"; then
  if [ -z "$MLIP_CUDA_LIBDIR" ] && [ -f ../make/config.mk ]; then
    MLIP_CUDA_LIBDIR=$(sed -n 's/^CUDA_LIBDIR *= *//p' ../make/config.mk | tail -1)
  fi
  if [ -z "$MLIP_CUDA_LIBDIR" ] || { [ ! -e "$MLIP_CUDA_LIBDIR/libcudart.so" ] && [ ! -e "$MLIP_CUDA_LIBDIR/libcudart.a" ]; }; then
    echo "Error: the MLIP library has GPU support but libcudart was not found."
    echo "       Set MLIP_CUDA_LIBDIR to the directory containing it."
    exit 1
  fi
  CUDA_LINK="-L$MLIP_CUDA_LIBDIR -lcudart -Wl,-rpath,$MLIP_CUDA_LIBDIR"
  echo "MLIP library has GPU support; linking libcudart from $MLIP_CUDA_LIBDIR"
fi

COMBINED_SYSLIB=$(printf '%s %s\n' "$BASE_SYSLIB" "$CUDA_LINK" | sed 's/^ *//; s/ *$//; s/  */ /g')

echo "Using MLIP library $MLIP_LIB"
echo "MLIP link flags: ${COMBINED_SYSLIB:-none}"
mkdir -p "$LAMMPS_PATH/lib/mlip" || exit 1
cp "$MLIP_LIB" "$LAMMPS_PATH/lib/mlip/lib_mlip_interface.a" || exit 1
sed "s|@MLIP_SYSLIB@|$COMBINED_SYSLIB|" LAMMPS/Makefile.lammps.template > "$LAMMPS_PATH/lib/mlip/Makefile.lammps" || exit 1
cp -r LAMMPS/USER-MLIP/ "$LAMMPS_PATH/src/" || exit 1
cp LAMMPS/Install.sh "$LAMMPS_PATH/src/USER-MLIP/" || exit 1
cp LAMMPS/README "$LAMMPS_PATH/src/USER-MLIP/" || exit 1
cd "$LAMMPS_PATH/src" || exit 1
make no-user-mlip || exit 1
make yes-user-mlip || exit 1
for pkg in $LAMMPS_EXTRA_PACKAGES; do
  make no-$pkg || exit 1
  make yes-$pkg || exit 1
done
