#!/bin/bash
#SBATCH --job-name=mlip-mps-build
#SBATCH --partition=AMD9554-common
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=build-%j.out
# Run from the experiment directory on calc with an isolated source tree as $1.
set -eo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
S="$PWD/${1:?relative source directory}"
if [[ ${SITE:-calc} == hse ]]; then
    module load cuda/12.9 intel/oneAPI_2022
    module load mpi/2021.7.1
    C=$(dirname "$(dirname "$(which nvcc)")")
    L=$HOME/paper_b9beadb_hse_20261114/lammps
    config=(--blas=embedded --gpu=sm_90)
    libs=(-lgfortran)
else
    source "$HOME/_Maslov/mlip3_gpu/env.sh"
    L="${LAMMPS_MPI:-$HOME/_Maslov/mlip2paper_bench/lammps_u1_mpi}"
    C=/opt/modules/nvidia/cuda/12.9
    test "$(git -C "$L" rev-parse HEAD)" = 26e5f79b4e5aa77b65fc4fbf314b206bf0530b45
    config=(--blas=mkl --gpu=sm_80,sm_89,sm_90)
    libs=(-L"$MKLROOT/lib" -lmkl_rt -Wl,-rpath,"$MKLROOT/lib")
fi
cmp "$S/interface-lammps/LAMMPS/USER-MLIP/pair_MLIP.h" "$L/src/pair_MLIP.h"
cd "$S"
mkdir -p build
date -Is
sha256sum src/gpu/mtpr_cuda.cu
nvcc --version
mpicxx -show
./configure --compiler=gnu "${config[@]}"
grep -Eq '^USE_MPI *= *1' make/config.mk
make -j"$SLURM_CPUS_PER_TASK" libinterface-gpu >build/make.log 2>&1 || { tail -60 build/make.log; exit 1; }
nm lib/lib_mlip_interface.a > build/library_symbols.txt
grep -q ' U MPI_Comm_split_type' build/library_symbols.txt
mpicxx -O3 -g -std=c++17 -DLAMMPS_GZIP -DLAMMPS_MEMALIGN=64 \
    -DMPICH_SKIP_MPICXX -DOMPI_SKIP_MPICXX=1 -I"$L/src" \
    -c interface-lammps/LAMMPS/USER-MLIP/pair_MLIP.cpp -o build/pair_MLIP.o
objects=()
for object in "$L"/src/Obj_mpi/*.o; do
    [[ "$object" == */pair_MLIP.o ]] || objects+=("$object")
done
mpicxx -O3 -g "${objects[@]}" build/pair_MLIP.o lib/lib_mlip_interface.a \
    "${libs[@]}" -L"$C/lib64" -lcudart -ldl \
    -Wl,-rpath,"$C/lib64" -o build/lmp
timeout 60 build/lmp -h > build/help.txt
ldd build/lmp > build/linkage.txt
if grep 'not found' build/linkage.txt; then exit 1; fi
sha256sum build/lmp lib/lib_mlip_interface.a src/gpu/mtpr_cuda.cu make/config.mk > build/identities.sha256
for header in mtpr_chain.h mtpr_warp.h mtpr_horner.h mtpr_bins.h; do
    if [[ -f src/gpu/$header ]]; then
        sha256sum "src/gpu/$header" >> build/identities.sha256
    fi
done
sha256sum src/gpu/mtpr_cuda{.h,_pot.h,_pot.cpp} src/external/interface.cpp \
    src/wrapper.h interface-lammps/LAMMPS/USER-MLIP/pair_MLIP.cpp >> build/identities.sha256
sha256sum "${objects[@]}" > build/lammps_objects.sha256
cat build/identities.sha256
date -Is
echo MPI_BUILD_COMPLETE
