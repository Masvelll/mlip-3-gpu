#!/bin/sh
# Installs the USER-MLIP package into LAMMPS and builds the given LAMMPS make target.
#
#   ./install.sh <path-to-lammps> <lammps-target> [make-args...]
#   e.g.  ./install.sh ~/lammps mpi -j 4
#
# See preinstall.sh for where the MLIP library is taken from and for optional variables.

LAMMPS_PATH=$1
TARGET=$2
if [ -n "$LAMMPS_PATH" ] && [ -d "$LAMMPS_PATH" ]; then
  LAMMPS_PATH=$(cd "$LAMMPS_PATH" && pwd) || exit 1
fi
here=$(cd "$(dirname "$0")" && pwd) || exit 1
cd "$here" || exit 1

if [ ! -d "$LAMMPS_PATH/src" ] || [ -z "$TARGET" ]; then
  echo "Error: run ./install.sh <path-to-lammps> <lammps-target> [make-args...]"
  exit 1
fi
shift 2

./preinstall.sh "$LAMMPS_PATH" || exit 1

cd "$LAMMPS_PATH/src" || exit 1
case "$TARGET" in
  *serial*) make mpi-stubs || exit 1 ;;
esac
make "$TARGET" "$@" || exit 1
cd "$here" || exit 1
cp "$LAMMPS_PATH/src/lmp_$TARGET" .
