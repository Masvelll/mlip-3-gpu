#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=18G
#SBATCH --time=00:20:00
#SBATCH --output=tbuild-%j.out
# Supply the CPU partition via sbatch (optional: MLIP_ENV_SCRIPT).
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
S=$PWD/${1:?configured MLIP tree}
D=$PWD/${2:?benchmark directory}
arch=${3:-80}
if [[ -n ${MLIP_ENV_SCRIPT:-} ]]; then source "$MLIP_ENV_SCRIPT"; fi
scripts=$PWD/test/gpu/tensor
profile=()
mkdir "$D"
case ${4:-control} in
  control) python3 "$scripts/control.py" "$S/src/gpu" "$D";;
  factors) python3 "$scripts/control.py" "$S/src/gpu" "$D" --independent;;
  train-tf32) python3 "$scripts/angular.py" "$S/src/gpu" train-tf32 "$D";;
  gram) cp "$scripts"/{profile.cu,syrk.cuh} "$D";;
  phases) cp "$S/src/gpu/mtpr_cuda_train.cu" "$D/profile.cu"
          cp "$S/src/gpu/mtpr_cuda_jac.cuh" "$D/"
          profile=(-DMLIP_TRAIN_TIMING);;
  *) echo "Use control, factors, train-tf32, gram or phases" >&2; exit 2;;
esac
mkdir "$D/bin"
cd "$D"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
date -Is
sha256sum "$S"/lib/lib_mlip_interface.a "$S"/src/gpu/mtpr_cuda_train.cu
nvcc --version
flags=(-O3 -std=c++14 -Xcompiler -fPIC -I"$S/src" -I"$S/src/gpu")
for sm in ${arch//,/ }; do flags+=(-gencode arch=compute_$sm,code=sm_$sm); done
nvcc "${flags[@]}" "${profile[@]}" -c profile.cu -o bin/profile.o
cuobjdump -sass bin/profile.o | awk '/Function :/ {fn=$NF} /[DH]MMA/ {count[fn]++} END {for(f in count) print "MMA",f,count[f]}' | cut -c1-180
read -ra extra_cpp <<<"$(sed -n 's/^CPPFLAGS *+= *//p' "$S/make/config.mk" | sed "s|-Iblas/cblas|-I$S/blas/cblas|g" | tr '\n' ' ')"
read -ra extra_cxx <<<"$(sed -n 's/^CXXFLAGS *+= *//p' "$S/make/config.mk" | tr '\n' ' ')"
read -ra syslibs <<<"$(sed -n 's/^INTERFACE_SYSLIB *= *//p' "$S/make/config.mk" | tail -1)"
cuda_lib=$(sed -n 's/^CUDA_LIBDIR *= *//p' "$S/make/config.mk" | tail -1)
cflags=(-O3 -std=c++11 -DMLIP_MPI "${extra_cpp[@]}" "${extra_cxx[@]}" -I"$S/src")
libs=("$S/lib/lib_mlip_interface.a" "${syslibs[@]}" -L"$cuda_lib" -lcudart -Wl,-rpath,"$cuda_lib" -ldl)
for src in slae grad; do
    mpicxx "${cflags[@]}" -DTEST_HEADER="\"gpu/${src}_test_gpu.cpp\"" \
        "$scripts/main.cpp" bin/profile.o "${libs[@]}" -o bin/"$src"
done
mpicxx "${cflags[@]}" "$S/src/mlp/mlp.cpp" bin/profile.o "${libs[@]}" -o bin/mlp
sha256sum *.cu *.cuh bin/{slae,grad,mlp,profile.o} | tee bin/checksums
date -Is
echo TRAIN_BUILD_COMPLETE
