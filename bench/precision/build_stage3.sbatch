#!/bin/bash
#SBATCH -p new
#SBATCH -J fp32-stage3-build
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -eo pipefail
source /etc/profile.d/modules.sh
module load devtoolset/11 mpi/impi-5.0.3
R=/beegfs/home/pmaslov/mlip-3_fp32
D=$R/bench/precision/stage3/build
mkdir -p "$D"
tar -cf "$D/../source.tar" -C "$R" src blas make configure Makefile interface-lammps
cd "$D"
tar -xf ../source.tar
./configure --blas=embedded --avx > configure.log
printf '\nCXXFLAGS += -ffp-contract=off\n' >> make/config.mk
make -j16 mlp libinterface > build.log 2>&1
mpicxx -O3 -std=c++11 -mavx -ffp-contract=off -DMLIP_MPI -Isrc -Iblas/cblas src/tools/precision_integration_test.cpp lib/lib_mlip_interface.a lib/lib_mlip_cblas.a -lgfortran -o bin/precision_integration_test
L=/beegfs/home/pmaslov/mylammps/src
mkdir -p lammps
cp "$L/force.cpp" "$L/style_pair.h" lammps/
cp interface-lammps/LAMMPS/USER-MLIP/pair_MLIP.{cpp,h} lammps/
printf '\n#include "pair_MLIP.h"\n' >> lammps/style_pair.h
for f in force pair_MLIP; do
 mpicxx -O3 -std=c++11 -ffp-contract=off -DLAMMPS_GZIP -DLAMMPS_MEMALIGN=64 -DMPICH_SKIP_MPICXX -DOMPI_SKIP_MPICXX=1 -I"$L" -I"$L/Obj_mpi" -c lammps/$f.cpp -o lammps/$f.o
done
mpicxx -o bin/lmp_stage3 "$L/Obj_mpi/main.o" lammps/force.o lammps/pair_MLIP.o "$L/liblammps_mpi.a" lib/lib_mlip_interface.a lib/lib_mlip_cblas.a -lgfortran -l:libz.so.1 -ldl
export I_MPI_FABRICS=shm
bin/precision_integration_test /beegfs/home/pmaslov/mlip-3_gpu/bench/slae/out_cn24_REF.mtp /beegfs/home/pmaslov/mlip-3_gpu/bench/slae/cn8.cfg
bin/precision_integration_test /beegfs/home/pmaslov/mlip2paper_bench/tavcrw/run/tav28.mtp /beegfs/home/pmaslov/mlip2paper_bench/tavcrw/data/test_in.cfg
bin/lmp_stage3 -h > lammps-help.txt
echo BUILD_AND_DISPATCH_OK
