#!/bin/bash
#SBATCH --job-name=mtp-fp32-prof
#SBATCH --partition=test
#SBATCH --cpus-per-task=10
#SBATCH --time=00:30:00
#SBATCH --output=fp32_prof-%x-%j.out
# Stage profile of the FP32 and FP64 block kernels (fp32_inference_plan.md): MODE=build compiles the
# fp32-inference tree (mlip3_fp32c.tar.gz) with the stop kernel mtpr_cuda_stop.cu -> bin/bench_gpu_stop;
# MODE=run times the stages on the job's GPU.
# Usage: MODE=build sbatch --export=ALL prof_hse.sh;  MODE=run GPU=<tag> sbatch --gres=gpu:<type>:1 --export=ALL prof_hse.sh
K=$HOME/mtp_kopt; module load cuda/12.9; C=$(dirname $(dirname $(which nvcc)))
if [ "$MODE" = build ]; then
  S=$K/src_fp32; rm -rf $S; mkdir -p $S; tar -xzf $K/mlip3_fp32c.tar.gz -C $S; cp $K/mtpr_cuda_stop.cu $S/src/gpu/mtpr_cuda.cu
  cd $S; ./configure --no-mpi --blas=embedded --gpu=sm_80,sm_90 > configure.log 2>&1 || { tail configure.log; exit 1; }
  make -j10 libinterface > build.log 2>&1 || { grep -E "error|Error" build.log | head -20; exit 1; }
  for d in bench_gpu parity_test_gpu; do
    g++ -O3 -std=c++11 -Isrc -Isrc/gpu -Iblas/cblas -I$C/include src/gpu/$d.cpp lib/lib_mlip_interface.a lib/lib_mlip_cblas.a \
      -lgfortran -L$C/lib64 -lcudart -ldl -Wl,-rpath,$C/lib64 -o $K/bin/${d}_stop || exit 1
  done; echo BUILD_OK; exit 0
fi
tag=${GPU:?}; OUT=$K/logs_fp32_prof_$tag; BENCH=$K/bin/bench_gpu_stop
echo "##### $(hostname) $(nvidia-smi --query-gpu=name,uuid,utilization.gpu --format=csv,noheader)"
pre=$(timeout -s KILL 120 $K/bin/parity_test_gpu_stop $K/tav/tav08.mtp $K/tav/test_ood_0K.cfg 2>&1 | tail -3)
case "$pre" in *"GPU PARITY PASS"*) echo "preflight: GPU ok";; *) echo "PREFLIGHT FAILED, not running: $pre"; nvidia-smi | head -20; exit 1;; esac
LO="shared8 shared16f shared12f"; HI="global8 global16f global12f"
CASES="k16 $K/run/k16.almtp $K/prof/k_bcc_8192.cfg 100 $LO
tav16 $K/tav/tav16.mtp $K/prof/tav_bcc_4394.cfg 100 $LO
sio24 $K/run/sio24.mtp $K/prof/sio_parity.cfg 30 $HI
tav24 $K/tav/tav24.mtp $K/prof/tav_bcc_4394.cfg 30 $HI
sio26 $K/run/sio26.mtp $K/prof/sio_parity.cfg 20 $HI
tav28 $K/tav/tav28.mtp $K/prof/tav_bcc_4394.cfg 15 $HI"
source $K/prof/prof_stages.sh; prof_stages
echo "##### done $(date)"
