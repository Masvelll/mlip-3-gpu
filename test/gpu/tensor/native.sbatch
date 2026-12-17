#!/bin/bash
#SBATCH --partition=AMD9554-common
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=00:20:00
#SBATCH --output=tbuild-%j.out
# Supply a clean, separate MLIP source directory as the first argument.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
S=$PWD/${1:?isolated MLIP tree}
load_env() {
    if [[ ${SITE:-calc} == hse ]]; then
        module load cuda/12.9 intel/oneAPI_2022
        module load mpi/2021.7.1
    elif [[ ${SITE:-calc} == calc ]]; then
        source "$HOME/_Maslov/mlip3_gpu/env.sh"
    fi
}
load_env
C=$(dirname "$(dirname "$(command -v nvcc)")")
cd "$S"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ${SITE:-calc} == hse ]]; then
    config=(--blas=embedded --gpu=sm_90)
    blas=(-lgfortran)
    extra=(-Iblas/cblas)
else
    config=(--blas=mkl "--gpu=${2:-sm_80,sm_89}")
    blas=(-L"$MKLROOT/lib" -lmkl_rt -Wl,-rpath,"$MKLROOT/lib")
    extra=(-DMLIP_INTEL_MKL -I"$MKLROOT/include")
fi
date -Is
nvcc --version
mpicxx -show
./configure --compiler=gnu "${config[@]}"
grep -Eq '^USE_MPI *= *1' make/config.mk
make -j"$SLURM_CPUS_PER_TASK" mlp libinterface-gpu >build_train.log 2>&1 || { tail -50 build_train.log; exit 1; }
cuobjdump -sass obj/gpu/mtpr_cuda_train.o | awk '
/arch = sm_/ {arch=$NF}
/Function :/ {fn=$NF}
/[DH]MMA/ && fn ~ /jac_contract/ {count[arch,$2]++}
END {for(f in count) {split(f,k,SUBSEP); print "MMA",k[1],k[2],count[f]}}'
cflags=(-O3 -std=c++11 -DMLIP_MPI -DMLIP_CUDA -Isrc -I"$C/include" "${extra[@]}")
libs=(lib/lib_mlip_interface.a "${blas[@]}" -L"$C/lib64" -lcudart -Wl,-rpath,"$C/lib64" -ldl)
for src in slae grad; do
    mpicxx "${cflags[@]}" -DTEST_HEADER="\"gpu/${src}_test_gpu.cpp\"" \
        "$SLURM_SUBMIT_DIR/test/gpu/tensor/main.cpp" "${libs[@]}" -o bin/"$src"
done
mpicxx "${cflags[@]}" "$SLURM_SUBMIT_DIR/test/gpu/tensor/predict.cpp" "${libs[@]}" -o bin/predict
mpicxx "${cflags[@]}" src/gpu/training_regression_test_gpu.cpp "${libs[@]}" \
    -Wl,--wrap=cudaMemGetInfo,--wrap=cudaMalloc,--wrap=cudaMemcpy -o bin/regression
sha256sum Makefile make/config.mk src/{mtpr.cpp,mtpr.h,mtpr_trainer.cpp,cfg_selection.cpp,cfg_selection.h,mlp/mlp_commands.cpp} \
    src/gpu/{grad_test_gpu.cpp,slae_test_gpu.cpp,mtpr_cuda_train.cu} lib/lib_mlip_interface.a \
    obj/gpu/mtpr_cuda_train.o bin/{slae,grad,mlp,predict,regression} >bin/checksums
if [[ -f src/gpu/mtpr_jac_plan.h ]]; then
    sha256sum src/gpu/{mtpr_jac_plan.h,mtpr_cuda_jac.cuh} >>bin/checksums
fi
if [[ -f src/gpu/mtpr_horner.h ]]; then
    sha256sum src/gpu/mtpr_horner.h >>bin/checksums
fi
if [[ -f src/gpu/mtpr_warp.h ]]; then
    sha256sum src/gpu/{mtpr_warp.h,mtpr_cuda.cu,mtpr_chain.h} >>bin/checksums
fi
cat bin/checksums
date -Is
echo TRAIN_BUILD_COMPLETE
