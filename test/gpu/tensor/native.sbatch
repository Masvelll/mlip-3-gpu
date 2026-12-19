#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=00:20:00
#SBATCH --output=tbuild-%j.out
# Supply the CPU partition via sbatch and a clean, separate MLIP source
# directory as $1 (optional: $2 GPU arch list, MLIP_ENV_SCRIPT, MLIP_BLAS).
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
S=$PWD/${1:?isolated MLIP tree}
if [[ -n ${MLIP_ENV_SCRIPT:-} ]]; then source "$MLIP_ENV_SCRIPT"; fi
cd "$S"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
blas="${MLIP_BLAS:-$([[ -n ${MKLROOT:-} ]] && echo mkl || echo embedded)}"
date -Is
nvcc --version
mpicxx -show
./configure --compiler=gnu --blas="$blas" "--gpu=${2:-sm_80,sm_89}"
grep -Eq '^USE_MPI *= *1' make/config.mk
read -ra extra_cpp <<<"$(sed -n 's/^CPPFLAGS *+= *//p' make/config.mk | tr '\n' ' ')"
read -ra extra_cxx <<<"$(sed -n 's/^CXXFLAGS *+= *//p' make/config.mk | tr '\n' ' ')"
read -ra syslibs <<<"$(sed -n 's/^INTERFACE_SYSLIB *= *//p' make/config.mk | tail -1)"
cuda_lib=$(sed -n 's/^CUDA_LIBDIR *= *//p' make/config.mk | tail -1)
make -j"$SLURM_CPUS_PER_TASK" mlp libinterface-gpu >build_train.log 2>&1 || { tail -50 build_train.log; exit 1; }
cuobjdump -sass obj/gpu/mtpr_cuda_train.o | awk '
/arch = sm_/ {arch=$NF}
/Function :/ {fn=$NF}
/[DH]MMA/ && fn ~ /jac_contract/ {count[arch,$2]++}
END {for(f in count) {split(f,k,SUBSEP); print "MMA",k[1],k[2],count[f]}}'
cflags=(-O3 -std=c++11 -DMLIP_MPI "${extra_cpp[@]}" "${extra_cxx[@]}" -Isrc)
libs=(lib/lib_mlip_interface.a "${syslibs[@]}" -L"$cuda_lib" -lcudart -Wl,-rpath,"$cuda_lib" -ldl)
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
