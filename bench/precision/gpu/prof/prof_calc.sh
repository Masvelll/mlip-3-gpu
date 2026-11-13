#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs_fp32/%x-%j.out
# Stage profile of the FP32 and FP64 block kernels on calc: builds the fp32-inference tree
# (fp32prof/mlip3_fp32c.tar.gz) with the stop kernel for the job's GPU architecture ARCH, then times
# the stages (prof_stages.sh).
# Usage: sbatch -p <partition> -J mtpion-fp32-prof-<gpu> --export=ALL,GPU=<tag>,ARCH=sm_89 prof_calc.sh
W=~/_Maslov/mlip2paper_bench; source ~/_Maslov/mlip3_gpu/env.sh; K=$W/fp32prof; C=/opt/modules/nvidia/cuda/12.9
tag=${GPU:?}; S=$K/src_$tag; OUT=$K/logs_$tag; BENCH=$K/bench_gpu_stop_$tag
echo "##### $(hostname) $(nvidia-smi --query-gpu=name,uuid,utilization.gpu --format=csv,noheader)"
rm -rf $S; mkdir -p $S; tar -xzf $K/mlip3_fp32c.tar.gz -C $S; cp $K/mtpr_cuda_stop.cu $S/src/gpu/mtpr_cuda.cu
cd $S; ./configure --no-mpi --compiler=gnu --blas=mkl --gpu=${ARCH:?} > configure.log 2>&1 || { tail configure.log; exit 1; }
sed -i "s/ -lgfortran//" make/config.mk
make -j16 libinterface > build.log 2>&1 || { grep -E "error" build.log | head -20; exit 1; }
for d in bench_gpu parity_test_gpu; do
  g++ -O3 -std=c++11 -Isrc -Isrc/gpu -I$MKLROOT/include -I$C/include src/gpu/$d.cpp lib/lib_mlip_interface.a \
    -L$MKLROOT/lib -lmkl_rt -L$C/lib64 -lcudart -Wl,-rpath,$C/lib64 -Wl,-rpath,$MKLROOT/lib -o $K/${d}_stop_$tag || exit 1
done; echo BUILD_OK
pre=$(timeout -s KILL 180 $K/parity_test_gpu_stop_$tag $W/tavcrw/run/tav08.mtp $W/tavcrw/data/test_ood_0K.cfg 2>&1 | tail -3)
case "$pre" in *"GPU PARITY PASS"*) echo "preflight: GPU ok";; *) echo "PREFLIGHT FAILED, not running: $pre"; nvidia-smi | head -20; exit 1;; esac
LO=${LO:-"shared shared12f sharedf"}; HI=${HI:-"global globalf global16f"}
CASES="k16 $W/run/k16.almtp $K/k_bcc_8192.cfg 100 $LO
cn16 $W/diamond1k/fitted16.mtp $W/kopt/diamond_4096.cfg 100 $LO
tav16 $W/tavcrw/run/tav16.mtp $K/tav_bcc_4394.cfg 100 $LO
cn24 $W/diamond1k/fitted24.mtp $W/kopt/diamond_4096.cfg 30 $HI
sio24 $W/run/sio24.mtp $W/kernel_auto/sio_parity.cfg 30 $HI
tav24 $W/tavcrw/run/tav24.mtp $K/tav_bcc_4394.cfg 30 $HI
sio26 $W/run/sio26.mtp $W/kernel_auto/sio_parity.cfg 20 $HI
tav28 $W/tavcrw/run/tav28.mtp $K/tav_bcc_4394.cfg 15 $HI"
source $K/prof_stages.sh; prof_stages
echo "##### done $(date)"
