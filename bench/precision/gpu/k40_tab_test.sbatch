#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH -J fp32-gpu-k40-tab-test
#SBATCH -N 1
#SBATCH --ntasks=6
#SBATCH --gres=gpu:1
#SBATCH --time=1:30:00
#SBATCH -o /beegfs/home/pmaslov/mlip-3_fp32/bench/precision/gpu/k40tab-%j.out
# Stage-1 power tables (FP32 variant sharedtf) on a K40: serial CUDA build of src_work.tar, FP64 parity
# unchanged, FP32 errors with and without tables, the overflow path (MLIP_GPU_TAB_CAP below the kept
# counts), kernel timings.
source /etc/profile.d/modules.sh
module load compilers/gcc-9
export PATH=/beegfs/home/pmaslov/miniconda3/envs/cuda118/bin:$PATH
CL=/beegfs/home/pmaslov/miniconda3/envs/cuda118/lib; CI=/beegfs/home/pmaslov/miniconda3/envs/cuda118/include
A=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/gpu; B=/beegfs/home/pmaslov/mlip-3_gpu/bench
T=/beegfs/home/pmaslov/mlip2paper_bench
L12=$B/precision/diamond_l12_rtx_20261113/recommended/model.mtp
TO="timeout -s KILL 900"
nvidia-smi -L
rm -rf $A/build3; mkdir -p $A/build3; cd $A/build3; tar -xf $A/src_work.tar
./configure --no-mpi --blas=embedded --gpu=sm_35,sm_80 > configure.log 2>&1 || { tail configure.log; exit 1; }
s=$(date +%s); make -j6 libinterface > build.log 2>&1 || { grep -E 'error|Error' build.log | head -30; exit 1; }
echo "libinterface built in $(( $(date +%s) - s )) s"
mkdir -p bin
for d in parity_test_gpu bench_gpu fallback_test_gpu; do
  g++ -O3 -std=c++11 -Isrc -Iblas/cblas -I$CI src/gpu/$d.cpp lib/lib_mlip_interface.a lib/lib_mlip_cblas.a \
      -lgfortran -L$CL -lcudart -ldl -Wl,-rpath,$CL -o bin/$d || exit 1
done
N=$A/build3/bin; mkdir -p $A/k40tab; cd $A/k40tab
timeout -s KILL 120 $N/parity_test_gpu $B/fitted16.mtp $B/diamond_512.cfg > preflight.log 2>&1 || { echo "PREFLIGHT FAILED"; tail -5 preflight.log; exit 1; }
p() { local l=$1; shift; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $TO $N/parity_test_gpu "$@" > $l.log 2>&1
  echo "$l: $(grep -E 'max \|dE\||max \|dF|CalcEFS path|LAMMPS path|GPU PARITY' $l.log | tr -s ' ' | tr '\n' ';' | cut -c1-330)"
  grep -h -o "block kernel [a-zA-Z0-9 ()]*:.*" $l.log | cut -c1-150 | sort -u | head -2; }
echo "##### 1. FP64 (default) unchanged"
p f64_cn16 X=0 -- $B/fitted16.mtp $B/diamond_512.cfg
p f64_tav08 X=0 -- $T/tavcrw/run/tav08.mtp $T/tavcrw/data/test_ood_0K.cfg
$TO $N/fallback_test_gpu $B/fitted16.mtp > fb.log 2>&1; echo "fallback_test_gpu: exit $? $(tail -1 fb.log | cut -c1-100)"
echo "##### 2. FP32: sharedf, sharedtf, sharedtf with tables too small (overflow path), auto; against the FP64 CPU loop"
for c in "cn16:$B/fitted16.mtp:$B/diamond_512.cfg" "c12:$L12:$B/diamond_512.cfg" "tav08:$T/tavcrw/run/tav08.mtp:$T/tavcrw/data/test_ood_0K.cfg" "tav16:$T/tavcrw/run/tav16.mtp:$T/tavcrw/data/test_ood_0K.cfg"; do
  IFS=: read l pot f <<< "$c"
  p ${l}_sharedf MLIP_GPU_VARIANT=sharedf -- $pot $f 1 fp32
  p ${l}_sharedtf MLIP_GPU_VARIANT=sharedtf -- $pot $f 1 fp32
  p ${l}_sharedtf_cap20 MLIP_GPU_VARIANT=sharedtf MLIP_GPU_TAB_CAP=20 -- $pot $f 1 fp32
  p ${l}_auto X=0 -- $pot $f 1 fp32
done
echo "##### 3. kernel timing, bench_gpu us/atom (diamond 4096 atoms; 100 calls)"
for c in "cn16:$B/fitted16.mtp" "c12:$L12"; do IFS=: read l pot <<< "$c"
  for v in shared sharedf sharedtf; do
    r=$(MLIP_GPU_VARIANT=$v $TO $N/bench_gpu $pot $B/diamond_4096.cfg 100 1 2>b_${l}_$v.err | tee b_${l}_$v.log | grep -E "us/atom|max" | tr '\n' ' ')
    echo "$l $v: $r | $(grep -o 'block kernel.*' b_${l}_$v.err | cut -c1-100)"
  done
done
echo "##### 4. 1000 calls with tables (K40 codegen check)"
MLIP_GPU_VARIANT=sharedtf $TO $N/bench_gpu $B/fitted16.mtp $B/diamond_4096.cfg 1000 1 > long_tab.log 2>&1; echo "L16 sharedtf: exit $? $(grep -E 'us/atom|max' long_tab.log | tr '\n' ' ')"
echo K40_DONE
