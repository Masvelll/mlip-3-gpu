#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH -J fp32-gpu-k40-build-test
#SBATCH -N 1
#SBATCH --ntasks=6
#SBATCH --gres=gpu:1
#SBATCH --time=1:30:00
#SBATCH -o /beegfs/home/pmaslov/mlip-3_fp32/bench/precision/gpu/k40-%j.out
# FP32 block kernel prototype on a K40: serial CUDA build (sm_35, sm_80) of the tarball src_work.tar,
# FP64 parity and timing against the paper-revision build, FP32 errors against the CPU FP64 path, timing.
source /etc/profile.d/modules.sh
module load compilers/gcc-9
export PATH=/beegfs/home/pmaslov/miniconda3/envs/cuda118/bin:$PATH
CL=/beegfs/home/pmaslov/miniconda3/envs/cuda118/lib; CI=/beegfs/home/pmaslov/miniconda3/envs/cuda118/include
A=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/gpu; B=/beegfs/home/pmaslov/mlip-3_gpu/bench
BASE=$B/merge_kopt/serial_cuda/bin
T=/beegfs/home/pmaslov/mlip2paper_bench
CN24=/beegfs/home/pmaslov/diamond/mtp24CN/init_mymlp/fitted4_24_short.mtp
TO="timeout -s KILL 900"
nvidia-smi -L
if [ "${BUILD:-1}" = 1 ]; then
  rm -rf $A/build; mkdir -p $A/build; cd $A/build; tar -xf $A/src_work.tar
  ./configure --no-mpi --blas=embedded --gpu=sm_35,sm_80 > configure.log 2>&1 || { tail configure.log; exit 1; }
  s=$(date +%s); make -j6 libinterface > build.log 2>&1 || { grep -E 'error|Error' build.log | head -30; exit 1; }
  echo "libinterface built in $(( $(date +%s) - s )) s"; grep -i "warning" build.log | grep -i "mtpr_cuda\|launch\|regist" | head
  mkdir -p bin
  for d in parity_test_gpu bench_gpu; do
    g++ -O3 -std=c++11 -Isrc -Iblas/cblas -I$CI src/gpu/$d.cpp lib/lib_mlip_interface.a lib/lib_mlip_cblas.a \
        -lgfortran -L$CL -lcudart -ldl -Wl,-rpath,$CL -o bin/$d || exit 1
  done
fi
N=$A/build/bin; mkdir -p $A/k40; cd $A/k40
timeout -s KILL 120 $N/parity_test_gpu $B/fitted16.mtp $B/diamond_512.cfg > preflight.log 2>&1 || { echo "PREFLIGHT FAILED"; tail -5 preflight.log; exit 1; }
echo "##### 1. FP64 unchanged: parity (tol 1e-9) and bench_gpu, new vs paper-revision build"
for v in auto shared global; do
  r=$(MLIP_GPU_VARIANT=$v $TO $N/parity_test_gpu $B/fitted16.mtp $B/diamond_512.cfg 2>&1 | tee p64_L16_$v.log | grep "GPU PARITY"); echo "L16 $v: $r"
done
for c in "L16:$B/fitted16.mtp:40" "L24:$CN24:10"; do IFS=: read l p reps <<< "$c"
  for v in shared global; do for b in base new; do bin=$N; [ $b = base ] && bin=$BASE
    r=$(MLIP_GPU_VARIANT=$v $TO $bin/bench_gpu $p $B/diamond_4096.cfg $reps 1 2>b64_${l}_${v}_$b.err | tee b64_${l}_${v}_$b.log | grep -E "us/atom|max" | tr '\n' ' ')
    echo "$l $v $b: $r | $(grep -o 'block kernel.*' b64_${l}_${v}_$b.err | cut -c1-110)"
  done; done
done
echo "##### 2. FP32 variants: errors against the CPU FP64 path (parity_test_gpu, tol 1)"
for c in "cn16:$B/fitted16.mtp:$B/diamond_512.cfg" "cn24:$CN24:$B/diamond_512.cfg" "tav28:$T/tavcrw/run/tav28.mtp:$T/tavcrw/data/test_ood_0K.cfg" \
         "sio26:$T/run/sio26.mtp:/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/sio_parity.cfg"; do IFS=: read l p f <<< "$c"
  for v in sharedf globalf; do
    MLIP_GPU_VARIANT=$v $TO $N/parity_test_gpu $p $f 1 > p32_${l}_$v.log 2>&1
    echo "$l $v: $(grep -E 'max \|dE\||max \|dF|max \|dStress|GPU PARITY' p32_${l}_$v.log | tr -s ' ' | tr '\n' ';') $(grep -o 'block kernel.*' p32_${l}_$v.log | cut -c1-90)"
  done
done
echo "##### 3. timing on the K40: bench_gpu us/atom, FP64 vs FP32 (diamond 4096 atoms)"
for c in "L16:$B/fitted16.mtp:40" "L24:$CN24:10"; do IFS=: read l p reps <<< "$c"
  for v in shared sharedf global globalf; do
    r=$(MLIP_GPU_VARIANT=$v $TO $N/bench_gpu $p $B/diamond_4096.cfg $reps 1 2>b32_${l}_$v.err | tee b32_${l}_$v.log | grep -E "us/atom|max" | tr '\n' ' ')
    echo "$l $v: $r | $(grep -o 'block kernel.*' b32_${l}_$v.err | cut -c1-110)"
  done
done
echo K40_DONE
