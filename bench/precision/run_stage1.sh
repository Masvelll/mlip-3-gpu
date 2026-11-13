#!/bin/bash
#SBATCH -J fp32-stage1-accuracy
#SBATCH -p new
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH -o /beegfs/home/pmaslov/mlip-3_fp32/bench/precision/results/stage1_%j.log
# Stage 1 of fp32_inference_plan.md: single-point errors of the FP32 / mixed variants vs FP64.
# One line per case: <tag> <potential> <cfg>; the cases run 16 at a time.
B=/beegfs/home/pmaslov/mlip-3_fp32/bin/precision_test
OUT=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/results
T=/beegfs/home/pmaslov/mlip2paper_bench/tavcrw
G=/beegfs/home/pmaslov/mlip-3_gpu/bench
S=/beegfs/home/pmaslov/mlip2paper_bench/run
{
for L in 04 08 12 16 20 24 28; do
  for s in test_in test_ood_0K test_ood_2000K; do echo "tav${L}_$s $T/run/tav$L.mtp $T/data/$s.cfg"; done
done
echo "cn16 $G/fitted16.mtp $G/train_c24/train_short.cfg"
echo "cn24 $G/slae/out_cn24_REF.mtp $G/train_c24/train_short.cfg"
for L in 18 20 22 24 26; do echo "sio$L $S/sio$L.mtp /beegfs/home/pmaslov/mlip-3_fp32/bench/precision/sio_parity.cfg"; done
} | xargs -P 16 -L 1 bash -c '/usr/bin/time -f "%e s" '$B' $1 $2 > '$OUT'/$0.txt 2>&1; echo "done $0"'
