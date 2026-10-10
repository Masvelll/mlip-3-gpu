#!/bin/sh
# Installs the USER-MLIP package into LAMMPS and builds the given LAMMPS make target.
#
#   ./install.sh <path-to-lammps> <lammps-target>      e.g.  ./install.sh ~/lammps mpi
#
# See preinstall.sh for where the MLIP library is taken from and for optional variables.

LAMMPS_PATH=$1
TARGET=$2
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"

if [ ! -d "$LAMMPS_PATH/src" ] || [ -z "$TARGET" ]; then echo "Error: run ./install.sh <path-to-lammps> <lammps-target>"; exit 1; fi

./preinstall.sh "$LAMMPS_PATH" || exit 1

cd $LAMMPS_PATH/src
make mpi-stubs
make $TARGET -lgfortran #intel_cpu_intelmpi
cd "$here"
cp $LAMMPS_PATH/src/lmp_$TARGET .
