#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH -J fp32-gpu-k40-option-test
#SBATCH -N 1
#SBATCH --ntasks=6
#SBATCH --gres=gpu:1
#SBATCH --time=1:30:00
#SBATCH -o /beegfs/home/pmaslov/mlip-3_fp32/bench/precision/gpu/k40opt-%j.out
# precision=fp32 at the C++ level on a K40 (parity_test_gpu ... fp32 | fp32cpu): serial CUDA build of
# src_work.tar, FP64 parity, FP32 errors of the block kernels and of the FP32 thread-per-site kernel
# against the FP64 CPU loop and against the CPU evaluator in the same precision.
source /etc/profile.d/modules.sh
module load compilers/gcc-9
export PATH=/beegfs/home/pmaslov/miniconda3/envs/cuda118/bin:$PATH
CL=/beegfs/home/pmaslov/miniconda3/envs/cuda118/lib; CI=/beegfs/home/pmaslov/miniconda3/envs/cuda118/include
A=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/gpu; B=/beegfs/home/pmaslov/mlip-3_gpu/bench
T=/beegfs/home/pmaslov/mlip2paper_bench
CN24=/beegfs/home/pmaslov/diamond/mtp24CN/init_mymlp/fitted4_24_short.mtp
TO="timeout -s KILL 900"
nvidia-smi -L
rm -rf $A/build2; mkdir -p $A/build2; cd $A/build2; tar -xf $A/src_work.tar
./configure --no-mpi --blas=embedded --gpu=sm_35,sm_80 > configure.log 2>&1 || { tail configure.log; exit 1; }
make -j6 libinterface > build.log 2>&1 || { grep -E 'error|Error' build.log | head -30; exit 1; }
mkdir -p bin
for d in parity_test_gpu bench_gpu fallback_test_gpu; do
  g++ -O3 -std=c++11 -Isrc -Iblas/cblas -I$CI src/gpu/$d.cpp lib/lib_mlip_interface.a lib/lib_mlip_cblas.a \
      -lgfortran -L$CL -lcudart -ldl -Wl,-rpath,$CL -o bin/$d || exit 1
done
echo BUILD_OK
N=$A/build2/bin; mkdir -p $A/k40opt; cd $A/k40opt
timeout -s KILL 120 $N/parity_test_gpu $B/fitted16.mtp $B/diamond_512.cfg > preflight.log 2>&1 || { echo "PREFLIGHT FAILED"; tail -5 preflight.log; exit 1; }
p() { # label env... -- args: runs parity_test_gpu, prints the summary
  local l=$1; shift; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $TO $N/parity_test_gpu "$@" > $l.log 2>&1
  echo "$l: $(grep -E 'max \|dE\||max \|dF|CalcEFS path|LAMMPS path|GPU PARITY' $l.log | tr -s ' ' | tr '\n' ';' | cut -c1-400)"
  grep -h -o "block kernel [a-zA-Z0-9 ()]*:.*\|MLIP_GPU_VARIANT=.*" $l.log | cut -c1-150 | sort -u | head -3
}
SIO=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/sio_parity.cfg
echo "##### 1. FP64 (default): parity, fallback test"
p f64_cn16 X=0 -- $B/fitted16.mtp $B/diamond_512.cfg
p f64_tav28 X=0 -- $T/tavcrw/run/tav28.mtp $T/tavcrw/data/test_ood_0K.cfg
p f64_cn16_site MLIP_GPU_KERNEL=site -- $B/fitted16.mtp $B/diamond_512.cfg
$TO $N/fallback_test_gpu $B/fitted16.mtp > fb.log 2>&1; echo "fallback_test_gpu: exit $? $(tail -1 fb.log | cut -c1-100)"
echo "##### 2. precision fp32, block kernels (auto): against the FP64 CPU loop, then against the CPU in FP32"
for c in "cn16:$B/fitted16.mtp:$B/diamond_512.cfg" "cn24:$CN24:$B/diamond_512.cfg" "tav28:$T/tavcrw/run/tav28.mtp:$T/tavcrw/data/test_ood_0K.cfg" "sio26:$T/run/sio26.mtp:$SIO"; do
  IFS=: read l pot f <<< "$c"
  p f32_$l X=0 -- $pot $f 1 fp32
  p f32cpu_$l X=0 -- $pot $f 1 fp32cpu
done
echo "##### 3. precision fp32, thread-per-site kernel (MLIP_GPU_KERNEL=site, and a forced shared variant that does not fit)"
for c in "cn16:$B/fitted16.mtp:$B/diamond_512.cfg" "tav28:$T/tavcrw/run/tav28.mtp:$T/tavcrw/data/test_ood_0K.cfg"; do
  IFS=: read l pot f <<< "$c"
  p f32_site_$l MLIP_GPU_KERNEL=site -- $pot $f 1 fp32
  p f32cpu_site_$l MLIP_GPU_KERNEL=site -- $pot $f 1 fp32cpu
done
p f32_sharedf_tav28 MLIP_GPU_VARIANT=sharedf -- $T/tavcrw/run/tav28.mtp $T/tavcrw/data/test_ood_0K.cfg 1 fp32
echo "##### 4. an FP64 variant named with precision fp32 is ignored"
p f32_envshared_cn16 MLIP_GPU_VARIANT=shared -- $B/fitted16.mtp $B/diamond_512.cfg 1 fp32
echo "##### 5. 1000 calls in FP32 (K40 codegen check), L16 and L24"
MLIP_GPU_VARIANT=autof $TO $N/bench_gpu $B/fitted16.mtp $B/diamond_4096.cfg 1000 1 > long_L16.log 2>&1; echo "L16: exit $? $(grep -E 'us/atom|max' long_L16.log | tr '\n' ' ')"
MLIP_GPU_VARIANT=autof $TO $N/bench_gpu $CN24 $B/diamond_4096.cfg 100 1 > long_L24.log 2>&1; echo "L24: exit $? $(grep -E 'us/atom|max' long_L24.log | tr '\n' ' ')"
echo K40_DONE
