#!/bin/bash
#SBATCH --job-name=mlip-mps-build
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=build-%j.out
# Run from the experiment directory with an isolated source tree as $1.
# Supply the CPU partition via sbatch and set LAMMPS_MPI to a prebuilt MPI
# LAMMPS tree (optional: MLIP_ENV_SCRIPT, MLIP_BLAS, MLIP_GPU_ARCH).
set -eo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
S="$PWD/${1:?relative source directory}"
if [[ -n ${MLIP_ENV_SCRIPT:-} ]]; then
    source "$MLIP_ENV_SCRIPT"
fi
L="${LAMMPS_MPI:?set LAMMPS_MPI to a prebuilt MPI LAMMPS source tree}"
blas="${MLIP_BLAS:-$([[ -n ${MKLROOT:-} ]] && echo mkl || echo embedded)}"
gpu_arch="${MLIP_GPU_ARCH:-sm_80,sm_89,sm_90}"
cmp "$S/interface-lammps/LAMMPS/USER-MLIP/pair_MLIP.h" "$L/src/pair_MLIP.h"
cd "$S"
mkdir -p build
date -Is
sha256sum src/gpu/mtpr_cuda.cu
nvcc --version
mpicxx -show
./configure --compiler=gnu --blas="$blas" --gpu="$gpu_arch"
grep -Eq '^USE_MPI *= *1' make/config.mk
read -ra libs <<<"$(sed -n 's/^INTERFACE_SYSLIB *= *//p' make/config.mk | tail -1)"
cuda_lib=$(sed -n 's/^CUDA_LIBDIR *= *//p' make/config.mk | tail -1)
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
    "${libs[@]}" -L"$cuda_lib" -lcudart -ldl \
    -Wl,-rpath,"$cuda_lib" -o build/lmp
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
